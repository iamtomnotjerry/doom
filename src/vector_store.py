from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any

from openai import NotFoundError, OpenAI

from src.chunking import build_openai_chunking_strategy
from src.cleaner import CleanedArticle

logger = logging.getLogger(__name__)

# OpenAI attributes constraints: max 16 keys, string values max 512 chars
MAX_ATTR_VALUE_LEN = 500
DEFAULT_BATCH_SIZE = 100
MAX_BATCH_SIZE = 2000
DEFAULT_UPLOAD_WORKERS = 8
DEFAULT_POLL_INTERVAL_SECONDS = 2.0
DEFAULT_MAX_POLL_SECONDS = 600.0
DEFAULT_API_TIMEOUT_SECONDS = 60.0


@dataclass(frozen=True)
class RemoteFileRecord:
    file_id: str
    article_id: str
    content_hash: str
    slug: str
    updated_at: str
    status: str
    usage_bytes: int


@dataclass(frozen=True)
class UploadBatchResult:
    uploaded_file_ids: dict[int, str]
    failed_article_ids: list[int]
    batch_completed: int
    batch_failed: int


def build_file_attributes(article: CleanedArticle) -> dict[str, str]:
    """Build OpenAI Vector Store file attributes used for stateless delta sync and filtering."""
    return {
        "article_id": str(article.id),
        "content_hash": article.content_hash,
        "slug": article.slug[:MAX_ATTR_VALUE_LEN],
        "title": article.title[:MAX_ATTR_VALUE_LEN],
        "html_url": article.html_url[:MAX_ATTR_VALUE_LEN],
        "updated_at": article.updated_at[:MAX_ATTR_VALUE_LEN],
        "category": article.category[:MAX_ATTR_VALUE_LEN],
        "section": article.section[:MAX_ATTR_VALUE_LEN],
    }


class OpenAIVectorStoreClient:
    """Wrapper around OpenAI Files and Vector Stores APIs (openai SDK v3)."""

    def __init__(
        self,
        api_key: str = "",
        *,
        client: OpenAI | None = None,
    ) -> None:
        self._owns_client = client is None
        if client is not None:
            self._client = client
        else:
            cleaned_key = api_key.strip()
            if not cleaned_key:
                raise ValueError("api_key is required when no OpenAI client is provided.")
            self._client = OpenAI(
                api_key=cleaned_key,
                max_retries=3,
                timeout=DEFAULT_API_TIMEOUT_SECONDS,
            )

    def __enter__(self) -> OpenAIVectorStoreClient:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_client and hasattr(self._client, "close"):
            self._client.close()

    def ensure_vector_store(
        self,
        vector_store_id: str,
        name: str,
        *,
        allow_create: bool = True,
    ) -> str | None:
        """Return configured vector store ID, reuse active store by name, or create if allowed."""
        if vector_store_id:
            store = self._client.vector_stores.retrieve(vector_store_id)
            if store.status == "expired":
                raise RuntimeError(f"Configured vector store {store.id} is expired.")
            logger.info("Using configured vector store: %s (%s)", store.id, store.name)
            return store.id

        for store in self._client.vector_stores.list(limit=100):
            if store.name == name and store.status != "expired":
                logger.info("Reusing existing vector store by name: %s (%s)", store.id, store.name)
                return store.id

        if not allow_create:
            logger.info("Dry-run: vector store %r does not exist yet (not creating).", name)
            return None

        created = self._client.vector_stores.create(name=name)
        logger.info("Created new vector store: %s (%s)", created.id, created.name)
        return created.id

    def list_files(self, vector_store_id: str) -> list[RemoteFileRecord]:
        """List all files currently attached to the vector store with their metadata attributes."""
        records: list[RemoteFileRecord] = []
        for vs_file in self._client.vector_stores.files.list(
            vector_store_id=vector_store_id,
            limit=100,
        ):
            attrs = vs_file.attributes or {}
            records.append(
                RemoteFileRecord(
                    file_id=vs_file.id,
                    article_id=str(attrs.get("article_id", "")).strip(),
                    content_hash=str(attrs.get("content_hash", "")).strip(),
                    slug=str(attrs.get("slug", "")).strip(),
                    updated_at=str(attrs.get("updated_at", "")).strip(),
                    status=str(vs_file.status),
                    usage_bytes=int(vs_file.usage_bytes or 0),
                )
            )
        return records

    def _upload_single_file(self, article: CleanedArticle) -> str:
        file_tuple = (
            f"{article.slug}.md",
            article.markdown.encode("utf-8"),
            "text/markdown",
        )
        uploaded = self._client.files.create(file=file_tuple, purpose="assistants")
        return uploaded.id

    def _poll_batch_with_timeout(
        self,
        vector_store_id: str,
        batch_id: str,
        *,
        poll_interval_seconds: float,
        max_poll_seconds: float,
    ) -> Any:
        deadline = time.monotonic() + max_poll_seconds
        while True:
            batch = self._client.vector_stores.file_batches.retrieve(
                batch_id=batch_id,
                vector_store_id=vector_store_id,
            )
            if batch.status != "in_progress":
                return batch
            if time.monotonic() >= deadline:
                logger.error(
                    "Batch %s timed out after %.1fs; cancelling.",
                    batch_id,
                    max_poll_seconds,
                )
                try:
                    self._client.vector_stores.file_batches.cancel(
                        batch_id=batch_id,
                        vector_store_id=vector_store_id,
                    )
                except Exception as exc:
                    logger.warning("Failed to cancel timed-out batch %s: %s", batch_id, exc)
                raise TimeoutError(f"Vector store batch {batch_id} timed out after {max_poll_seconds}s")
            time.sleep(poll_interval_seconds)

    def _safe_delete_raw_file(self, file_id: str) -> None:
        try:
            self._client.files.delete(file_id=file_id)
        except NotFoundError:
            pass
        except Exception as exc:
            logger.warning("Failed to delete orphaned file %s: %s", file_id, exc)

    def _safe_delete_file(self, vector_store_id: str, file_id: str) -> None:
        try:
            self.delete_file(vector_store_id, file_id)
        except Exception as exc:
            logger.warning("Failed to prune bad file %s: %s", file_id, exc)

    def upload_articles(
        self,
        vector_store_id: str,
        articles: list[CleanedArticle],
        *,
        max_tokens: int,
        overlap_tokens: int,
        batch_size: int = DEFAULT_BATCH_SIZE,
        max_workers: int = DEFAULT_UPLOAD_WORKERS,
        poll_interval_seconds: float = DEFAULT_POLL_INTERVAL_SECONDS,
        max_poll_seconds: float = DEFAULT_MAX_POLL_SECONDS,
    ) -> UploadBatchResult:
        """Upload Markdown articles in bounded batches with timeout and orphan-file cleanup."""
        if (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, int)
            or not (1 <= batch_size <= MAX_BATCH_SIZE)
        ):
            raise ValueError(
                f"batch_size must be an integer between 1 and {MAX_BATCH_SIZE}, got {batch_size!r}"
            )
        if isinstance(max_workers, bool) or not isinstance(max_workers, int) or max_workers < 1:
            raise ValueError(f"max_workers must be an integer >= 1, got {max_workers!r}")

        # Deduplicate by article ID to prevent duplicate orphan uploads
        unique_articles: list[CleanedArticle] = []
        seen_ids: set[int] = set()
        for article in articles:
            if article.id not in seen_ids:
                seen_ids.add(article.id)
                unique_articles.append(article)

        if not unique_articles:
            return UploadBatchResult(
                uploaded_file_ids={},
                failed_article_ids=[],
                batch_completed=0,
                batch_failed=0,
            )

        chunking_strategy = build_openai_chunking_strategy(max_tokens, overlap_tokens)
        uploaded_file_ids: dict[int, str] = {}
        failed_article_ids: list[int] = []
        batch_completed = 0
        batch_failed = 0

        # Process one batch at a time so a mid-run failure never orphans later batches
        for start in range(0, len(unique_articles), batch_size):
            batch_articles = unique_articles[start : start + batch_size]
            batch_uploaded: dict[int, str] = {}
            articles_by_id = {a.id: a for a in batch_articles}

            workers = max(1, min(max_workers, len(batch_articles)))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                future_map = {
                    pool.submit(self._upload_single_file, art): art.id
                    for art in batch_articles
                }
                for future in as_completed(future_map):
                    aid = future_map[future]
                    try:
                        batch_uploaded[aid] = future.result()
                    except Exception as exc:
                        logger.error("Failed to upload article %s to Files API: %s", aid, exc)
                        failed_article_ids.append(aid)

            if not batch_uploaded:
                continue

            file_items: list[dict[str, Any]] = []
            file_id_to_article_id: dict[str, int] = {}
            for aid, fid in batch_uploaded.items():
                file_id_to_article_id[fid] = aid
                file_items.append(
                    {
                        "file_id": fid,
                        "attributes": build_file_attributes(articles_by_id[aid]),
                        "chunking_strategy": chunking_strategy,
                    }
                )

            created_batch_id: str | None = None
            try:
                created_batch = self._client.vector_stores.file_batches.create(
                    vector_store_id=vector_store_id,
                    files=file_items,
                )
                created_batch_id = created_batch.id
                batch = self._poll_batch_with_timeout(
                    vector_store_id,
                    created_batch_id,
                    poll_interval_seconds=poll_interval_seconds,
                    max_poll_seconds=max_poll_seconds,
                )
            except Exception as exc:
                logger.error("Vector store batch failed for %d files: %s", len(file_items), exc)
                if created_batch_id is not None and not isinstance(exc, TimeoutError):
                    try:
                        self._client.vector_stores.file_batches.cancel(
                            batch_id=created_batch_id,
                            vector_store_id=vector_store_id,
                        )
                    except Exception as cancel_exc:
                        logger.warning(
                            "Failed to cancel failed batch %s: %s", created_batch_id, cancel_exc
                        )
                for aid, fid in batch_uploaded.items():
                    failed_article_ids.append(aid)
                    if created_batch_id is not None:
                        self._safe_delete_file(vector_store_id, fid)
                    else:
                        self._safe_delete_raw_file(fid)
                batch_failed += len(batch_uploaded)
                continue

            counts = batch.file_counts
            completed_count = int(counts.completed)
            failed_count = int(counts.failed)
            cancelled_count = int(counts.cancelled)
            logger.info(
                "Vector store batch %s finished: status=%s completed=%d failed=%d cancelled=%d",
                batch.id,
                batch.status,
                completed_count,
                failed_count,
                cancelled_count,
            )

            # Fast path: entire batch completed cleanly
            if (
                batch.status == "completed"
                and completed_count == len(file_items)
                and failed_count == 0
                and cancelled_count == 0
            ):
                uploaded_file_ids.update(batch_uploaded)
                batch_completed += completed_count
                continue

            # Strict reconciliation: query completed files explicitly (allowlist)
            completed_fids: set[str] = set()
            try:
                for ok_file in self._client.vector_stores.file_batches.list_files(
                    batch_id=batch.id,
                    vector_store_id=vector_store_id,
                    filter="completed",
                    limit=100,
                ):
                    completed_fids.add(ok_file.id)
            except Exception as exc:
                logger.error("Failed to list completed files for batch %s: %s", batch.id, exc)

            for aid, fid in batch_uploaded.items():
                if fid in completed_fids:
                    uploaded_file_ids[aid] = fid
                    batch_completed += 1
                else:
                    failed_article_ids.append(aid)
                    batch_failed += 1
                    logger.error(
                        "Article %s (file_id=%s) did not complete indexing in batch %s; pruning.",
                        aid,
                        fid,
                        batch.id,
                    )
                    self._safe_delete_file(vector_store_id, fid)

        return UploadBatchResult(
            uploaded_file_ids=uploaded_file_ids,
            failed_article_ids=failed_article_ids,
            batch_completed=batch_completed,
            batch_failed=batch_failed,
        )

    def delete_file(self, vector_store_id: str, file_id: str) -> None:
        """Detach a file from the vector store and delete the underlying OpenAI file object."""
        first_error: Exception | None = None
        try:
            self._client.vector_stores.files.delete(
                file_id=file_id,
                vector_store_id=vector_store_id,
            )
        except NotFoundError:
            logger.debug("Vector store file %s already absent from %s", file_id, vector_store_id)
        except Exception as exc:
            first_error = exc

        try:
            self._client.files.delete(file_id=file_id)
        except NotFoundError:
            logger.debug("Underlying file %s already deleted", file_id)
        except Exception as exc:
            if first_error is None:
                first_error = exc

        if first_error is not None:
            raise first_error

    def get_store_stats(self, vector_store_id: str) -> dict[str, int]:
        """Retrieve server-side file counts and storage usage bytes for a vector store."""
        store = self._client.vector_stores.retrieve(vector_store_id)
        counts = store.file_counts
        return {
            "total_files": int(counts.total),
            "completed_files": int(counts.completed),
            "failed_files": int(counts.failed),
            "in_progress_files": int(counts.in_progress),
            "usage_bytes": int(store.usage_bytes or 0),
        }
