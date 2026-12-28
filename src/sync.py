from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass
from typing import Any

from src.chunking import analyze_markdown_chunks
from src.cleaner import CleanedArticle
from src.vector_store import OpenAIVectorStoreClient, RemoteFileRecord

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DeltaPlan:
    to_add: list[CleanedArticle]
    to_update: list[CleanedArticle]
    skipped: list[CleanedArticle]
    replace_old_files: dict[int, list[str]]
    cleanup_file_ids: list[str]


@dataclass(frozen=True)
class SyncReport:
    vector_store_id: str
    dry_run: bool
    total_scraped: int
    added: int
    updated: int
    skipped: int
    failed: int
    stale_deleted: int
    files_embedded: int
    chunks_embedded: int
    tokens_embedded: int
    total_corpus_chunks: int
    total_files_in_store: int
    store_usage_bytes: int
    duration_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def plan_delta(
    articles: list[CleanedArticle],
    remote_files: list[RemoteFileRecord],
) -> DeltaPlan:
    """Compare freshly cleaned articles against remote vector-store metadata (pure function)."""
    completed_by_aid: dict[str, list[RemoteFileRecord]] = {}
    in_progress_hashes: dict[str, set[str]] = {}
    cleanup_file_ids: list[str] = []

    for rec in remote_files:
        if rec.status in {"failed", "cancelled"}:
            cleanup_file_ids.append(rec.file_id)
            continue
        if not rec.article_id:
            continue
        if rec.status == "in_progress":
            in_progress_hashes.setdefault(rec.article_id, set()).add(rec.content_hash)
            continue
        if rec.status != "completed":
            continue
        completed_by_aid.setdefault(rec.article_id, []).append(rec)

    to_add: list[CleanedArticle] = []
    to_update: list[CleanedArticle] = []
    skipped: list[CleanedArticle] = []
    replace_old_files: dict[int, list[str]] = {}
    seen_article_ids: set[int] = set()

    for article in articles:
        if article.id in seen_article_ids:
            continue
        seen_article_ids.add(article.id)

        aid_key = str(article.id)
        if article.content_hash in in_progress_hashes.get(aid_key, set()):
            skipped.append(article)
            continue

        recs = completed_by_aid.get(aid_key, [])
        if not recs:
            to_add.append(article)
            continue

        matching = [r for r in recs if r.content_hash == article.content_hash]
        if matching:
            skipped.append(article)
            keep_id = matching[0].file_id
            for extra in recs:
                if extra.file_id != keep_id:
                    cleanup_file_ids.append(extra.file_id)
        else:
            to_update.append(article)
            replace_old_files[article.id] = [r.file_id for r in recs]

    return DeltaPlan(
        to_add=to_add,
        to_update=to_update,
        skipped=skipped,
        replace_old_files=replace_old_files,
        cleanup_file_ids=cleanup_file_ids,
    )


def run_delta_sync(
    articles: list[CleanedArticle],
    store_client: OpenAIVectorStoreClient,
    *,
    vector_store_id: str,
    vector_store_name: str,
    max_tokens: int,
    overlap_tokens: int,
    dry_run: bool = False,
) -> SyncReport:
    """Execute stateless delta sync against OpenAI Vector Store."""
    started = time.monotonic()

    resolved_vs_id = store_client.ensure_vector_store(vector_store_id, vector_store_name)
    remote_files = store_client.list_files(resolved_vs_id)
    plan = plan_delta(articles, remote_files)

    # Precompute chunk statistics for full corpus and delta candidates
    stats_by_id = {
        a.id: analyze_markdown_chunks(
            a.markdown,
            max_tokens=max_tokens,
            overlap_tokens=overlap_tokens,
        )
        for a in articles
    }
    total_corpus_chunks = sum(st.chunks for st in stats_by_id.values())

    logger.info(
        "Delta plan for %s: to_add=%d to_update=%d skipped=%d stale_cleanup=%d (dry_run=%s)",
        resolved_vs_id,
        len(plan.to_add),
        len(plan.to_update),
        len(plan.skipped),
        len(plan.cleanup_file_ids),
        dry_run,
    )

    if dry_run:
        delta_articles = [*plan.to_add, *plan.to_update]
        store_stats = store_client.get_store_stats(resolved_vs_id)
        return SyncReport(
            vector_store_id=resolved_vs_id,
            dry_run=True,
            total_scraped=len(articles),
            added=len(plan.to_add),
            updated=len(plan.to_update),
            skipped=len(plan.skipped),
            failed=0,
            stale_deleted=0,
            files_embedded=len(delta_articles),
            chunks_embedded=sum(stats_by_id[a.id].chunks for a in delta_articles),
            tokens_embedded=sum(stats_by_id[a.id].tokens for a in delta_articles),
            total_corpus_chunks=total_corpus_chunks,
            total_files_in_store=store_stats["completed_files"],
            store_usage_bytes=store_stats["usage_bytes"],
            duration_seconds=round(time.monotonic() - started, 2),
        )

    upload_queue = [*plan.to_add, *plan.to_update]
    upload_result = store_client.upload_articles(
        resolved_vs_id,
        upload_queue,
        max_tokens=max_tokens,
        overlap_tokens=overlap_tokens,
    )

    actual_added = [a for a in plan.to_add if a.id in upload_result.uploaded_file_ids]
    actual_updated = [a for a in plan.to_update if a.id in upload_result.uploaded_file_ids]
    embedded_articles = [*actual_added, *actual_updated]

    # Safely remove old file versions ONLY for updated articles whose new version succeeded
    files_to_delete: list[str] = list(plan.cleanup_file_ids)
    for updated_article in actual_updated:
        files_to_delete.extend(plan.replace_old_files.get(updated_article.id, []))

    stale_deleted = 0
    for old_file_id in files_to_delete:
        try:
            store_client.delete_file(resolved_vs_id, old_file_id)
            stale_deleted += 1
        except Exception as exc:
            logger.warning("Failed to delete stale file %s: %s", old_file_id, exc)

    store_stats = store_client.get_store_stats(resolved_vs_id)
    duration = round(time.monotonic() - started, 2)

    return SyncReport(
        vector_store_id=resolved_vs_id,
        dry_run=False,
        total_scraped=len(articles),
        added=len(actual_added),
        updated=len(actual_updated),
        skipped=len(plan.skipped),
        failed=len(upload_result.failed_article_ids),
        stale_deleted=stale_deleted,
        files_embedded=len(embedded_articles),
        chunks_embedded=sum(stats_by_id[a.id].chunks for a in embedded_articles),
        tokens_embedded=sum(stats_by_id[a.id].tokens for a in embedded_articles),
        total_corpus_chunks=total_corpus_chunks,
        total_files_in_store=store_stats["completed_files"],
        store_usage_bytes=store_stats["usage_bytes"],
        duration_seconds=duration,
    )
