from __future__ import annotations

import json
import logging
import os
import re
from typing import Any

import httpx

from src.config import redact_secrets

logger = logging.getLogger(__name__)

GITHUB_API_VERSION = "2022-11-28"
GIST_ID_RE = re.compile(r"^[0-9a-fA-F]{16,64}$")
MAX_HISTORY_ROWS = 30
HISTORY_HEADER = (
    "# Daily Knowledge Base Sync Log\n\n"
    "| Timestamp (UTC) | Source | Scraped | Added | Updated | Skipped | Deleted | Failed | Files | Est. Chunks | Store Files | Duration | Exit |\n"
    "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n"
)


def _safe_cell(value: object) -> str:
    return str(value).replace("\r", " ").replace("\n", " ").replace("|", "\\|").strip()


def format_history_row(payload: dict[str, Any]) -> str:
    duration = float(payload.get("duration_seconds") or 0.0)
    est_chunks = payload.get(
        "estimated_chunks_embedded",
        payload.get("chunks_embedded", 0),
    )
    return (
        f"| {_safe_cell(payload.get('timestamp_utc', ''))} "
        f"| {_safe_cell(payload.get('run_source') or 'local')} "
        f"| {int(payload.get('total_scraped', 0))} "
        f"| {int(payload.get('added', 0))} "
        f"| {int(payload.get('updated', 0))} "
        f"| {int(payload.get('skipped', 0))} "
        f"| {int(payload.get('stale_deleted', 0))} "
        f"| {int(payload.get('failed', 0))} "
        f"| {int(payload.get('files_embedded', 0))} "
        f"| {int(est_chunks)} "
        f"| {int(payload.get('total_files_in_store', 0))} "
        f"| {duration:.2f}s "
        f"| {int(payload.get('exit_code', 1))} |"
    )


def merge_history_markdown(existing_md: str, new_row: str) -> str:
    existing_rows = [
        line
        for line in existing_md.splitlines()
        if line.startswith("| ")
        and not line.startswith("| Timestamp")
        and not line.startswith("| ---")
    ]
    new_ts = new_row.split("|")[1].strip() if "|" in new_row else ""
    deduped = [r for r in existing_rows if not (new_ts and r.startswith(f"| {new_ts} |"))]
    rows = [new_row, *deduped][:MAX_HISTORY_ROWS]
    return HISTORY_HEADER + "\n".join(rows) + "\n"


def publish_run_to_gist(
    payload: dict[str, Any],
    *,
    gist_id: str | None = None,
    token: str | None = None,
    client: httpx.Client | None = None,
) -> str | None:
    """Publish latest_run.json and run_history.md to a public GitHub Gist if configured.

    Aborts without overwriting history if the prior Gist state cannot be read cleanly.
    """
    resolved_gist_id = (gist_id if gist_id is not None else os.getenv("LOG_GIST_ID", "")).strip()
    resolved_token = (token if token is not None else os.getenv("LOG_GIST_TOKEN", "")).strip()
    if not resolved_gist_id or not resolved_token:
        return None
    if not GIST_ID_RE.fullmatch(resolved_gist_id):
        logger.warning("Skipping Gist publish: LOG_GIST_ID has invalid format.")
        return None

    headers = {
        "Authorization": f"Bearer {resolved_token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": GITHUB_API_VERSION,
        "User-Agent": "doom-kb-sync/1.0",
    }
    url = f"https://api.github.com/gists/{resolved_gist_id}"
    owns_client = client is None
    http = client or httpx.Client(timeout=15.0)

    try:
        get_resp = http.get(url, headers=headers)
        get_resp.raise_for_status()
        data = get_resp.json()
        if not isinstance(data, dict):
            logger.warning("Skipping Gist publish: unexpected GET response type %s.", type(data).__name__)
            return None
        files = data.get("files")
        if not isinstance(files, dict):
            logger.warning("Skipping Gist publish: missing or invalid 'files' object in GET response.")
            return None
        history_meta = files.get("run_history.md") or {}
        if not isinstance(history_meta, dict):
            logger.warning("Skipping Gist publish: invalid 'run_history.md' metadata in GET response.")
            return None
        if history_meta.get("truncated"):
            logger.warning("Skipping Gist publish: existing run_history.md is truncated.")
            return None
        existing_md = str(history_meta.get("content") or "")

        safe_payload = dict(payload)
        if isinstance(safe_payload.get("error"), str):
            safe_payload["error"] = redact_secrets(safe_payload["error"])

        updated_history = merge_history_markdown(existing_md, format_history_row(safe_payload))
        patch_body = {
            "files": {
                "latest_run.json": {"content": json.dumps(safe_payload, indent=2) + "\n"},
                "run_history.md": {"content": updated_history},
            }
        }
        patch_resp = http.patch(url, headers=headers, json=patch_body)
        patch_resp.raise_for_status()
        patch_data = patch_resp.json()
        if not isinstance(patch_data, dict):
            logger.warning("Skipping Gist URL extraction: unexpected PATCH response type %s.", type(patch_data).__name__)
            return f"https://gist.github.com/{resolved_gist_id}"
        html_url = str(patch_data.get("html_url") or f"https://gist.github.com/{resolved_gist_id}")
        logger.info("Published public run log artifact to %s", html_url)
        return html_url
    except Exception as exc:
        logger.warning("Could not publish run log to Gist: %s", redact_secrets(str(exc)))
        return None
    finally:
        if owns_client:
            http.close()
