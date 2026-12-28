from __future__ import annotations

import logging
import math
import re
import time
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import unquote, urlparse

import httpx

logger = logging.getLogger(__name__)

DEFAULT_USER_AGENT = "doom-kb-sync/1.0"
DEFAULT_TIMEOUT_SECONDS = 20.0
DEFAULT_MAX_RETRIES = 3
MAX_RETRY_AFTER_SECONDS = 60.0
MAX_SLUG_LENGTH = 120
RETRYABLE_4XX_CODES = {408, 425, 429}


@dataclass(frozen=True)
class RawArticle:
    id: int
    title: str
    slug: str
    html_url: str
    body_html: str
    updated_at: str
    edited_at: str
    category: str
    section: str
    labels: tuple[str, ...]


def extract_slug(html_url: str, article_id: int) -> str:
    """Extract a deterministic, unique, filesystem-safe slug from a Zendesk article URL."""
    path = unquote(urlparse(html_url).path).rstrip("/")
    raw_segment = path.split("/")[-1] if path else ""
    cleaned = re.sub(r"[^a-z0-9-]+", "-", raw_segment.lower()).strip("-")
    id_str = str(article_id)
    if not cleaned:
        return id_str
    if not (cleaned == id_str or cleaned.startswith(f"{id_str}-")):
        cleaned = f"{id_str}-{cleaned}"
    return cleaned[:MAX_SLUG_LENGTH].rstrip("-") or id_str


def _parse_retry_after(header_value: str | None, fallback: float) -> float:
    """Parse numeric or HTTP-date Retry-After header, clamped safely to [0, 60] seconds."""
    if not header_value:
        return min(MAX_RETRY_AFTER_SECONDS, max(0.0, fallback))
    raw = header_value.strip()
    try:
        seconds = float(raw)
        if not math.isfinite(seconds):
            return min(MAX_RETRY_AFTER_SECONDS, max(0.0, fallback))
        return min(MAX_RETRY_AFTER_SECONDS, max(0.0, seconds))
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = (dt - datetime.now(timezone.utc)).total_seconds()
        return min(MAX_RETRY_AFTER_SECONDS, max(0.0, delta))
    except (TypeError, ValueError):
        return min(MAX_RETRY_AFTER_SECONDS, max(0.0, fallback))


class ZendeskScraper:
    """Fetches published Help Center articles and taxonomy from Zendesk API v2."""

    def __init__(
        self,
        base_url: str,
        *,
        client: httpx.Client | None = None,
        max_retries: int = DEFAULT_MAX_RETRIES,
    ) -> None:
        if max_retries < 0:
            raise ValueError(f"max_retries must be >= 0, got {max_retries}")
        self.base_url = base_url.rstrip("/")
        parsed_base = urlparse(self.base_url)
        self._allowed_scheme = parsed_base.scheme.lower()
        self._allowed_netloc = parsed_base.netloc.lower()
        if self._allowed_scheme not in {"http", "https"} or not self._allowed_netloc:
            raise ValueError(f"Invalid Zendesk base_url: {base_url!r}")
        self.max_retries = max_retries
        self._owns_client = client is None
        self._client = client or httpx.Client(
            timeout=DEFAULT_TIMEOUT_SECONDS,
            headers={"User-Agent": DEFAULT_USER_AGENT},
            follow_redirects=True,
        )

    def __enter__(self) -> ZendeskScraper:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def _validate_same_origin(self, url: str) -> None:
        parsed = urlparse(url)
        if (
            parsed.scheme.lower() != self._allowed_scheme
            or parsed.netloc.lower() != self._allowed_netloc
        ):
            raise ValueError(f"Refusing cross-origin pagination URL: {url!r}")

    def _get_json(self, url: str) -> dict[str, Any]:
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self._client.get(url)
                if response.status_code in RETRYABLE_4XX_CODES or response.status_code >= 500:
                    last_error = httpx.HTTPStatusError(
                        f"Retryable HTTP {response.status_code}",
                        request=response.request,
                        response=response,
                    )
                    if attempt >= self.max_retries:
                        break
                    wait_seconds = _parse_retry_after(
                        response.headers.get("Retry-After"),
                        fallback=float(2**attempt),
                    )
                    logger.warning(
                        "HTTP %d on %s; retry %d/%d in %.1fs",
                        response.status_code,
                        url,
                        attempt + 1,
                        self.max_retries,
                        wait_seconds,
                    )
                    time.sleep(wait_seconds)
                    continue
                response.raise_for_status()
                payload = response.json()
                if not isinstance(payload, dict):
                    raise ValueError(f"Expected JSON object from {url}, got {type(payload).__name__}")
                return payload
            except (httpx.HTTPError, ValueError) as exc:
                if (
                    isinstance(exc, httpx.HTTPStatusError)
                    and 400 <= exc.response.status_code < 500
                    and exc.response.status_code not in RETRYABLE_4XX_CODES
                ):
                    raise
                last_error = exc
                if attempt >= self.max_retries:
                    break
                backoff = float(2**attempt)
                logger.warning(
                    "Request failed (%s) on %s; retry %d/%d in %.1fs",
                    exc,
                    url,
                    attempt + 1,
                    self.max_retries,
                    backoff,
                )
                time.sleep(backoff)

        raise RuntimeError(f"Failed to fetch {url} after {self.max_retries + 1} attempts") from last_error

    def _iter_paginated(self, initial_url: str, key: str) -> Iterator[dict[str, Any]]:
        next_url: str | None = initial_url
        visited: set[str] = set()
        while next_url:
            if next_url in visited:
                raise RuntimeError(
                    f"Detected pagination cycle at {next_url!r}; aborting to prevent truncated scrape."
                )
            self._validate_same_origin(next_url)
            visited.add(next_url)
            payload = self._get_json(next_url)
            raw_items = payload.get(key)
            if raw_items is None:
                items: list[Any] = []
            elif isinstance(raw_items, list):
                items = raw_items
            else:
                raise ValueError(
                    f"Expected list for {key!r} from {next_url}, got {type(raw_items).__name__}"
                )
            for item in items:
                if not isinstance(item, dict):
                    raise ValueError(
                        f"Expected dict item in {key!r} from {next_url}, got {type(item).__name__}"
                    )
                yield item
            raw_next = payload.get("next_page")
            if raw_next is not None and not isinstance(raw_next, str):
                raise ValueError(
                    f"Expected string or null for 'next_page' from {next_url}, got {type(raw_next).__name__}"
                )
            next_url = raw_next.strip() or None if isinstance(raw_next, str) else None

    def _fetch_taxonomy(self) -> tuple[dict[int, str], dict[int, tuple[str, int]]]:
        categories = {
            int(c["id"]): str(c.get("name") or "").strip()
            for c in self._iter_paginated(
                f"{self.base_url}/categories.json?per_page=100",
                "categories",
            )
        }
        sections = {
            int(s["id"]): (str(s.get("name") or "").strip(), int(s.get("category_id") or 0))
            for s in self._iter_paginated(
                f"{self.base_url}/sections.json?per_page=100",
                "sections",
            )
        }
        return categories, sections

    def fetch_articles(self, *, limit: int = 0) -> list[RawArticle]:
        """Fetch published, non-empty articles sorted by updated_at descending."""
        categories, sections = self._fetch_taxonomy()

        url = f"{self.base_url}/articles.json?per_page=100&sort_by=updated_at&sort_order=desc"
        articles: list[RawArticle] = []
        seen_ids: set[int] = set()
        skipped_draft_or_empty = 0

        for item in self._iter_paginated(url, "articles"):
            if item.get("draft"):
                skipped_draft_or_empty += 1
                continue
            body = (item.get("body") or "").strip()
            if not body:
                skipped_draft_or_empty += 1
                continue

            article_id = int(item["id"])
            if article_id in seen_ids:
                continue
            seen_ids.add(article_id)
            section_id = int(item.get("section_id") or 0)
            section_name, category_id = sections.get(section_id, ("", 0))
            category_name = categories.get(category_id, "")
            html_url = str(item.get("html_url") or "").strip()
            updated_at = str(item.get("updated_at") or "")
            edited_at = str(item.get("edited_at") or updated_at)

            articles.append(
                RawArticle(
                    id=article_id,
                    title=str(item.get("title") or "").strip(),
                    slug=extract_slug(html_url, article_id),
                    html_url=html_url,
                    body_html=body,
                    updated_at=updated_at,
                    edited_at=edited_at,
                    category=category_name,
                    section=section_name,
                    labels=tuple(str(lbl) for lbl in (item.get("label_names") or ())),
                )
            )
            if limit > 0 and len(articles) >= limit:
                break

        logger.info(
            "Scraped %d published articles (skipped %d draft/empty)",
            len(articles),
            skipped_draft_or_empty,
        )
        return articles
