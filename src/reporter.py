from __future__ import annotations

import json
import logging
import os
from typing import Any

import httpx

logger = logging.getLogger(__name__)

GITHUB_API_VERSION = "2022-11-28"
MAX_HISTORY_ROWS = 30
HISTORY_HEADER = (
    "# Daily Knowledge Base Sync Log\n\n"
    "| Timestamp (UTC) | Source | Scraped | Added | Updated | Skipped | Failed | Files | Chunks | Store Files | Duration | Exit |\n"
    "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n"
)


def format_history_row(payload: dict[str, Any]) -> str:
    return (
        f"| {payload['timestamp_utc']} "
        f"| {payload.get('run_source', 'local')} "
        f"| {payload['total_scraped']} "
        f"| {payload['added']} "
        f"| {payload['updated']} "
        f"| {payload['skipped']} "
        f"| {payload['failed']} "
        f"| {payload['files_embedded']} "
        f"| {payload.get('estimated_chunks_embedded', payload.get('chunks_embedded', 0))} "
        f"| {payload['total_files_in_store']} "
        f"| {payload['duration_seconds']:.2f}s "
        f"| {payload['exit_code']} |"
    )


def merge_history_markdown(existing_md: str, new_row: str) -> str:
    existing_rows = [
        line
        for line in existing_md.splitlines()
        if line.startswith("| 20")
    ]
    rows = [new_row, *existing_rows][:MAX_HISTORY_ROWS]
    return HISTORY_HEADER + "\n".join(rows) + "\n"


def publish_run_to_gist(
    payload: dict[str, Any],
    *,
    gist_id: str | None = None,
    token: str | None = None,
    client: httpx.Client | None = None,
) -> str | None:
    """Publish latest_run.json and run_history.md to a public GitHub Gist if configured.

    Returns the public Gist URL on success, or None when unconfigured or on error.
    """
    resolved_gist_id = (gist_id if gist_id is not None else os.getenv("LOG_GIST_ID", "")).strip()
    resolved_token = (token if token is not None else os.getenv("LOG_GIST_TOKEN", "")).strip()
    if not resolved_gist_id or not resolved_token:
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
        existing_md = ""
        get_resp = http.get(url, headers=headers)
        if get_resp.status_code == 200:
            files = get_resp.json().get("files") or {}
            existing_md = (files.get("run_history.md") or {}).get("content") or ""

        updated_history = merge_history_markdown(existing_md, format_history_row(payload))
        patch_body = {
            "files": {
                "latest_run.json": {"content": json.dumps(payload, indent=2) + "\n"},
                "run_history.md": {"content": updated_history},
            }
        }
        patch_resp = http.patch(url, headers=headers, json=patch_body)
        patch_resp.raise_for_status()
        html_url = str(patch_resp.json().get("html_url") or f"https://gist.github.com/{resolved_gist_id}")
        logger.info("Published public run log artifact to %s", html_url)
        return html_url
    except Exception as exc:
        logger.warning("Could not publish run log to Gist %s: %s", resolved_gist_id, exc)
        return None
    finally:
        if owns_client:
            http.close()
