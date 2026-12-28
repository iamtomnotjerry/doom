from __future__ import annotations

import json

import httpx

from src.reporter import merge_history_markdown, publish_run_to_gist


def _sample_payload() -> dict[str, object]:
    return {
        "timestamp_utc": "2026-12-28T13:30:00Z",
        "run_source": "gcp-cloud-run",
        "exit_code": 0,
        "total_scraped": 399,
        "added": 0,
        "updated": 1,
        "skipped": 398,
        "failed": 0,
        "files_embedded": 1,
        "chunks_embedded": 3,
        "total_files_in_store": 399,
        "duration_seconds": 8.42,
    }


def test_publish_skips_when_unconfigured() -> None:
    assert publish_run_to_gist(_sample_payload(), gist_id="", token="") is None


def test_publish_updates_gist_and_prepends_history() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "files": {
                        "run_history.md": {
                            "content": "| 2026-12-27T02:00:00Z | gcp-cloud-run | 399 | 0 | 0 | 399 | 0 | 0 | 0 | 399 | 6.10s | 0 |\n"
                        }
                    }
                },
            )
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(200, json={"html_url": "https://gist.github.com/iamtomnotjerry/abc123"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    url = publish_run_to_gist(_sample_payload(), gist_id="abc123", token="ghp_test", client=client)

    assert url == "https://gist.github.com/iamtomnotjerry/abc123"
    files = captured["body"]["files"]
    assert '"added": 0' in files["latest_run.json"]["content"]
    history = files["run_history.md"]["content"]
    assert "2026-12-28T13:30:00Z" in history
    assert "2026-12-27T02:00:00Z" in history
    assert history.index("2026-12-28") < history.index("2026-12-27")


def test_merge_history_caps_rows() -> None:
    old = "\n".join(f"| 2026-12-{i:02d}T00:00:00Z | x |" for i in range(1, 32))
    merged = merge_history_markdown(old, "| 2026-12-31T12:00:00Z | newest |")
    data_rows = [line for line in merged.splitlines() if line.startswith("| 20")]
    assert len(data_rows) == 30
    assert data_rows[0].startswith("| 2026-12-31T12:00:00Z")
