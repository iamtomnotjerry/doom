from __future__ import annotations

import json

import httpx

from src.reporter import format_history_row, merge_history_markdown, publish_run_to_gist

VALID_GIST_ID = "b69be39afefc553821b0b7aa2668c93b"


def _sample_payload(*, run_source: str = "github-actions-docker") -> dict[str, object]:
    return {
        "timestamp_utc": "2026-12-28T13:30:00Z",
        "run_source": run_source,
        "exit_code": 0,
        "total_scraped": 399,
        "added": 0,
        "updated": 1,
        "skipped": 398,
        "stale_deleted": 1,
        "failed": 0,
        "files_embedded": 1,
        "estimated_chunks_embedded": 3,
        "total_files_in_store": 399,
        "duration_seconds": 8.42,
    }


def test_publish_skips_when_unconfigured_or_invalid_gist_id() -> None:
    assert publish_run_to_gist(_sample_payload(), gist_id="", token="") is None
    assert publish_run_to_gist(_sample_payload(), gist_id="../../user/repos", token="ghp_test") is None


def test_publish_aborts_without_wiping_history_on_non_200_get() -> None:
    patch_called = {"called": False}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(502, text="Bad Gateway")
        patch_called["called"] = True
        return httpx.Response(200, json={"html_url": "https://gist.github.com/x"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    result = publish_run_to_gist(_sample_payload(), gist_id=VALID_GIST_ID, token="ghp_test", client=client)
    assert result is None
    assert patch_called["called"] is False


def test_publish_updates_gist_and_prepends_history() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "files": {
                        "run_history.md": {
                            "truncated": False,
                            "content": "| 2026-12-27T02:17:00Z | github-actions-docker | 399 | 0 | 0 | 399 | 0 | 0 | 0 | 0 | 399 | 6.10s | 0 |\n",
                        }
                    }
                },
            )
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(200, json={"html_url": f"https://gist.github.com/iamtomnotjerry/{VALID_GIST_ID}"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    url = publish_run_to_gist(_sample_payload(), gist_id=VALID_GIST_ID, token="ghp_test", client=client)

    assert url == f"https://gist.github.com/iamtomnotjerry/{VALID_GIST_ID}"
    files = captured["body"]["files"]
    assert '"added": 0' in files["latest_run.json"]["content"]
    history = files["run_history.md"]["content"]
    assert "2026-12-28T13:30:00Z" in history
    assert "2026-12-27T02:17:00Z" in history
    assert history.index("2026-12-28") < history.index("2026-12-27")


def test_format_history_row_escapes_pipes_and_newlines() -> None:
    row = format_history_row(_sample_payload(run_source="ci|bad\ninjected"))
    assert "\n" not in row
    assert "ci\\|bad injected" in row


def test_merge_history_caps_rows() -> None:
    old = "\n".join(f"| 2026-12-{i:02d}T00:00:00Z | x |" for i in range(1, 32))
    merged = merge_history_markdown(old, "| 2026-12-31T12:00:00Z | newest |")
    data_rows = [
        line
        for line in merged.splitlines()
        if line.startswith("| ") and not line.startswith("| Timestamp") and not line.startswith("| ---")
    ]
    assert len(data_rows) == 30
    assert data_rows[0].startswith("| 2026-12-31T12:00:00Z")


def test_publish_aborts_on_truncated_or_invalid_gist_payload() -> None:
    for resp_json in [
        {"files": {"run_history.md": {"truncated": True, "content": "..."}}},
        ["not-a-dict"],
        {"files": "not-a-dict"},
    ]:
        patch_called = {"called": False}

        def handler(request: httpx.Request, body: object = resp_json) -> httpx.Response:
            if request.method == "GET":
                return httpx.Response(200, json=body)
            patch_called["called"] = True
            return httpx.Response(200, json={"html_url": "https://gist.github.com/x"})

        client = httpx.Client(transport=httpx.MockTransport(handler))
        res = publish_run_to_gist(_sample_payload(), gist_id=VALID_GIST_ID, token="ghp_test", client=client)
        assert res is None
        assert patch_called["called"] is False


def test_publish_redacts_secrets_in_error_payload() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, json={"files": {}})
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(200, json={"html_url": f"https://gist.github.com/x/{VALID_GIST_ID}"})

    payload = {**_sample_payload(), "error": "Boom using sk-proj-supersecret123456"}
    client = httpx.Client(transport=httpx.MockTransport(handler))
    url = publish_run_to_gist(payload, gist_id=VALID_GIST_ID, token="ghp_test", client=client)
    assert url is not None
    latest_json = captured["body"]["files"]["latest_run.json"]["content"]
    assert "supersecret123456" not in latest_json
    assert "sk-[REDACTED]" in latest_json
