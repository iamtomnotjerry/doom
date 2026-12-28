from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass
from typing import Any

from src.chunking import analyze_markdown_chunks
from src.cleaner import CleanedArticle
from src.vector_store import OpenAIVectorStoreClient, RemoteFileRecord

logger = logging.getLogger(__name__)

# Safety cap: refuse automatic upstream deletion if >20% of store disappears in one run
DEFAULT_MAX_DELETE_RATIO = 0.20


@dataclass(frozen=True)
class DeltaPlan:
    to_add: list[CleanedArticle]
    to_update: list[CleanedArticle]
    skipped: list[CleanedArticle]
    replace_old_files: dict[int, list[str]]
    cleanup_file_ids: list[str]
    deleted_upstream_ids: list[str]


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
    estimated_chunks_embedded: int
    tokens_embedded: int
    estimated_corpus_chunks: int
    total_files_in_store: int
    store_usage_bytes: int
    duration_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def plan_delta(
    articles: list[CleanedArticle],
    remote_files: list[RemoteFileRecord],
    *,
    prune_deleted: bool = False,
    max_delete_ratio: float = DEFAULT_MAX_DELETE_RATIO,
) -> DeltaPlan:
    """Compare freshly cleaned articles against remote vector-store metadata (pure function)."""
    completed_by_aid: dict[str, list[RemoteFileRecord]] = {}
    in_progress_by_aid: dict[str, list[RemoteFileRecord]] = {}
    cleanup_file_ids: list[str] = []

    for rec in remote_files:
        if rec.status in {"failed", "cancelled"}:
            cleanup_file_ids.append(rec.file_id)
            continue
        if not rec.article_id:
            continue
        if rec.status == "in_progress":
            in_progress_by_aid.setdefault(rec.article_id, []).append(rec)
            continue
        if rec.status != "completed":
            continue
        completed_by_aid.setdefault(rec.article_id, []).append(rec)

    if in_progress_by_aid:
        logger.warning(
            "Observed %d article(s) with remote status=in_progress",
            len(in_progress_by_aid),
        )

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
        in_flight = in_progress_by_aid.get(aid_key, [])
        if any(r.content_hash == article.content_hash for r in in_flight):
            skipped.append(article)
            continue

        stale_in_flight_ids = [r.file_id for r in in_flight]
        recs = completed_by_aid.get(aid_key, [])
        if not recs:
            to_add.append(article)
            if stale_in_flight_ids:
                replace_old_files[article.id] = stale_in_flight_ids
            continue

        matching = [r for r in recs if r.content_hash == article.content_hash]
        if matching:
            skipped.append(article)
            keep_id = matching[0].file_id
            for extra in recs:
                if extra.file_id != keep_id:
                    cleanup_file_ids.append(extra.file_id)
            cleanup_file_ids.extend(stale_in_flight_ids)
        else:
            to_update.append(article)
            replace_old_files[article.id] = [r.file_id for r in recs] + stale_in_flight_ids

    # Guarded upstream deletion sync (only on full scrapes, never when --limit is set)
    deleted_upstream_ids: list[str] = []
    if prune_deleted and completed_by_aid:
        seen_keys = {str(aid) for aid in seen_article_ids}
        missing_aids = [aid for aid in completed_by_aid if aid not in seen_keys]
        delete_ratio = len(missing_aids) / len(completed_by_aid)
        if missing_aids:
            if delete_ratio <= max_delete_ratio:
                for missing_aid in missing_aids:
                    for rec in completed_by_aid[missing_aid]:
                        deleted_upstream_ids.append(rec.file_id)
                        cleanup_file_ids.append(rec.file_id)
            else:
                logger.warning(
                    "Blast-radius guard skipped deleting %d/%d remote articles (%.1f%% > %.1f%% cap).",
                    len(missing_aids),
                    len(completed_by_aid),
                    delete_ratio * 100,
                    max_delete_ratio * 100,
                )

    return DeltaPlan(
        to_add=to_add,
        to_update=to_update,
        skipped=skipped,
        replace_old_files=replace_old_files,
        cleanup_file_ids=cleanup_file_ids,
        deleted_upstream_ids=deleted_upstream_ids,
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
    prune_deleted: bool = False,
) -> SyncReport:
    """Execute stateless delta sync against OpenAI Vector Store."""
    started = time.monotonic()

    # Deduplicate upfront so counts and chunk stats reconcile 1:1
    unique_articles: list[CleanedArticle] = []
    seen_ids: set[int] = set()
    for art in articles:
        if art.id not in seen_ids:
            seen_ids.add(art.id)
            unique_articles.append(art)

    resolved_vs_id = store_client.ensure_vector_store(
        vector_store_id,
        vector_store_name,
        allow_create=not dry_run,
    )
    remote_files = store_client.list_files(resolved_vs_id) if resolved_vs_id else []
    plan = plan_delta(unique_articles, remote_files, prune_deleted=prune_deleted)

    stats_by_id = {
        a.id: analyze_markdown_chunks(
            a.markdown,
            max_tokens=max_tokens,
            overlap_tokens=overlap_tokens,
        )
        for a in unique_articles
    }
    estimated_corpus_chunks = sum(st.chunks for st in stats_by_id.values())

    logger.info(
        "Delta plan for %s: to_add=%d to_update=%d skipped=%d stale_cleanup=%d upstream_deleted=%d (dry_run=%s)",
        resolved_vs_id or "<not-created>",
        len(plan.to_add),
        len(plan.to_update),
        len(plan.skipped),
        len(plan.cleanup_file_ids),
        len(plan.deleted_upstream_ids),
        dry_run,
    )

    if dry_run:
        store_stats = (
            store_client.get_store_stats(resolved_vs_id)
            if resolved_vs_id
            else {"completed_files": 0, "usage_bytes": 0}
        )
        return SyncReport(
            vector_store_id=resolved_vs_id or "",
            dry_run=True,
            total_scraped=len(unique_articles),
            added=len(plan.to_add),
            updated=len(plan.to_update),
            skipped=len(plan.skipped),
            failed=0,
            stale_deleted=0,
            files_embedded=0,
            estimated_chunks_embedded=0,
            tokens_embedded=0,
            estimated_corpus_chunks=estimated_corpus_chunks,
            total_files_in_store=store_stats["completed_files"],
            store_usage_bytes=store_stats["usage_bytes"],
            duration_seconds=round(time.monotonic() - started, 2),
        )

    assert resolved_vs_id is not None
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

    # Safely remove old file versions ONLY for articles whose new version completed indexing
    files_to_delete: list[str] = list(plan.cleanup_file_ids)
    for succeeded_article in embedded_articles:
        files_to_delete.extend(plan.replace_old_files.get(succeeded_article.id, []))

    stale_deleted = 0
    for old_file_id in dict.fromkeys(files_to_delete):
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
        total_scraped=len(unique_articles),
        added=len(actual_added),
        updated=len(actual_updated),
        skipped=len(plan.skipped),
        failed=len(upload_result.failed_article_ids),
        stale_deleted=stale_deleted,
        files_embedded=len(embedded_articles),
        estimated_chunks_embedded=sum(stats_by_id[a.id].chunks for a in embedded_articles),
        tokens_embedded=sum(stats_by_id[a.id].tokens for a in embedded_articles),
        estimated_corpus_chunks=estimated_corpus_chunks,
        total_files_in_store=store_stats["completed_files"],
        store_usage_bytes=store_stats["usage_bytes"],
        duration_seconds=duration,
    )
