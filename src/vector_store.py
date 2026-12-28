from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any

from openai import NotFoundError, OpenAI

from src.chunking import build_openai_chunking_strategy
from src.cleaner import CleanedArticle

logger = logging.getLogger(__name__)

# OpenAI attributes constraint: string values max 512 chars
MAX_ATTR_VALUE_LEN = 500
DEFAULT_BATCH_SIZE = 100
DEFAULT_UPLOAD_WORKERS = 8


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
    """Build OpenAI Vector Store file attributes used for stateless delta sync."""
    return {
        "article_id": str(article.id),
        "content_hash": article.content_hash,
        "slug": article.slug[:MAX_ATTR_VALUE_LEN],
        "html_url": article.html_url[:MAX_ATTR_VALUE_LEN],
        "updated_at": article.updated_at[:MAX_ATTR_VALUE_LEN],
        "category": article.category[:MAX_ATTR_VALUE_LEN],
    }


class OpenAIVectorStoreClient:
    """Wrapper around OpenAI Files and Vector Stores APIs (openai SDK v3)."""

    def __init__(
        self,
        api_key: str = "",
        *,
        client: OpenAI | None = None,
    ) -> None:
        if client is not None:
            self._client = client
        else:
            if not api_key:
                raise ValueError("api_key is required when no OpenAI client is provided.")
            self._client = OpenAI(api_key=api_key, max_retries=3)

    def ensure_vector_store(self, vector_store_id: str, name: str) -> str:
        """Return an existing vector store ID, reuse one with matching name, or create it."""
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

    def upload_articles(
        self,
        vector_store_id: str,
        articles: list[CleanedArticle],
        *,
        max_tokens: int,
        overlap_tokens: int,
        batch_size: int = DEFAULT_BATCH_SIZE,
        max_workers: int = DEFAULT_UPLOAD_WORKERS,
    ) -> UploadBatchResult:
        """Upload Markdown articles to OpenAI Files API and attach them to the vector store."""
        if not articles:
            return UploadBatchResult(
                uploaded_file_ids={},
                failed_article_ids=[],
                batch_completed=0,
                batch_failed=0,
            )

        chunking_strategy = build_openai_chunking_strategy(max_tokens, overlap_tokens)
        uploaded_file_ids: dict[int, str] = {}
        failed_article_ids: list[int] = []
        articles_by_id = {article.id: article for article in articles}

        # Step 1: Upload raw Markdown files concurrently to OpenAI Files API
        workers = max(1, min(max_workers, len(articles)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            future_map = {
                pool.submit(self._upload_single_file, article): article.id
                for article in articles
            }
            for future in as_completed(future_map):
                article_id = future_map[future]
                try:
                    uploaded_file_ids[article_id] = future.result()
                except Exception as exc:
                    logger.error("Failed to upload article %s to Files API: %s", article_id, exc)
                    failed_article_ids.append(article_id)

        # Step 2: Attach uploaded files to Vector Store in batches with per-file metadata + chunking
        batch_completed = 0
        batch_failed = 0
        file_items: list[dict[str, Any]] = []
        file_id_to_article_id: dict[str, int] = {}

        for article_id, file_id in uploaded_file_ids.items():
            article = articles_by_id[article_id]
            file_id_to_article_id[file_id] = article_id
            file_items.append(
                {
                    "file_id": file_id,
                    "attributes": build_file_attributes(article),
                    "chunking_strategy": chunking_strategy,
                }
            )

        for start in range(0, len(file_items), batch_size):
            chunk_items = file_items[start : start + batch_size]
            batch = self._client.vector_stores.file_batches.create_and_poll(
                vector_store_id=vector_store_id,
                files=chunk_items,
            )
            counts = batch.file_counts
            failed_count = int(counts.failed)
            cancelled_count = int(counts.cancelled)
            batch_completed += int(counts.completed)
            batch_failed += failed_count + cancelled_count
            logger.info(
                "Vector store batch %s finished: status=%s completed=%d failed=%d cancelled=%d",
                batch.id,
                batch.status,
                counts.completed,
                failed_count,
                cancelled_count,
            )

            # Reconcile any failed or cancelled files and prune orphaned OpenAI file objects
            for status_filter, count_val in (("failed", failed_count), ("cancelled", cancelled_count)):
                if count_val <= 0:
                    continue
                for bad_file in self._client.vector_stores.file_batches.list_files(
                    batch_id=batch.id,
                    vector_store_id=vector_store_id,
                    filter=status_filter,
                    limit=100,
                ):
                    bad_aid = file_id_to_article_id.get(bad_file.id)
                    if bad_aid is not None:
                        uploaded_file_ids.pop(bad_aid, None)
                        if bad_aid not in failed_article_ids:
                            failed_article_ids.append(bad_aid)
                    logger.error(
                        "Indexing %s for article %s (file_id=%s): %s",
                        status_filter,
                        bad_aid,
                        bad_file.id,
                        bad_file.last_error,
                    )
                    self.delete_file(vector_store_id, bad_file.id)

        return UploadBatchResult(
            uploaded_file_ids=uploaded_file_ids,
            failed_article_ids=failed_article_ids,
            batch_completed=batch_completed,
            batch_failed=batch_failed,
        )

    def delete_file(self, vector_store_id: str, file_id: str) -> None:
        """Detach a file from the vector store and delete the underlying OpenAI file object."""
        try:
            self._client.vector_stores.files.delete(
                file_id=file_id,
                vector_store_id=vector_store_id,
            )
        except NotFoundError:
            logger.debug("Vector store file %s already absent from %s", file_id, vector_store_id)

        try:
            self._client.files.delete(file_id=file_id)
        except NotFoundError:
            logger.debug("Underlying file %s already deleted", file_id)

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
