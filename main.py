from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from src.cleaner import clean_article, save_markdown
from src.config import load_settings
from src.scraper import ZendeskScraper
from src.sync import SyncReport, run_delta_sync
from src.reporter import publish_run_to_gist
from src.vector_store import OpenAIVectorStoreClient

logger = logging.getLogger("doom")


def configure_logging() -> None:
    handler = logging.StreamHandler(sys.stdout)
    formatter = logging.Formatter(
        fmt="%(asctime)sZ [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )
    formatter.converter = time.gmtime
    handler.setFormatter(formatter)

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    # Keep noisy HTTP client debug/info logs quiet
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("httpx2").setLevel(logging.WARNING)
    logging.getLogger("httpcore2").setLevel(logging.WARNING)


def _non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("--limit must be >= 0")
    return parsed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scrape support articles, normalize to Markdown, and delta-sync to OpenAI Vector Store."
    )
    parser.add_argument(
        "--limit",
        type=_non_negative_int,
        default=0,
        help="Optional max number of articles to process (0 = all published articles).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute delta counts without uploading or deleting any files in OpenAI.",
    )
    parser.add_argument(
        "--skip-save-local",
        action="store_true",
        help="Do not write cleaned Markdown files to local disk.",
    )
    parser.add_argument(
        "--summary-path",
        type=Path,
        default=Path("run_summary.json"),
        help="Path to write JSON run summary artifact.",
    )
    return parser.parse_args(argv)


def write_summary(report: SyncReport, summary_path: Path, exit_code: int) -> dict[str, object]:
    payload: dict[str, object] = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "run_source": os.getenv("RUN_SOURCE", "local").strip() or "local",
        "exit_code": exit_code,
        **report.to_dict(),
    }
    if summary_path.parent != Path("."):
        summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def log_report(report: SyncReport) -> None:
    logger.info("=== SYNC SUMMARY ===")
    logger.info("Vector Store ID      : %s", report.vector_store_id)
    logger.info("Mode                 : %s", "DRY-RUN" if report.dry_run else "LIVE")
    logger.info("Articles scraped     : %d", report.total_scraped)
    logger.info(
        "Delta counts         : added=%d updated=%d skipped=%d failed=%d stale_deleted=%d",
        report.added,
        report.updated,
        report.skipped,
        report.failed,
        report.stale_deleted,
    )
    logger.info(
        "Embedded this run    : files=%d chunks=%d tokens=%d",
        report.files_embedded,
        report.estimated_chunks_embedded,
        report.tokens_embedded,
    )
    logger.info(
        "Vector store totals  : completed_files=%d corpus_chunks=%d usage_bytes=%d",
        report.total_files_in_store,
        report.estimated_corpus_chunks,
        report.store_usage_bytes,
    )
    logger.info("Duration             : %.2fs", report.duration_seconds)


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    args = parse_args(argv)

    try:
        settings = load_settings(require_api_key=True)
    except ValueError as exc:
        logger.error("Configuration error: %s", exc)
        return 1

    try:
        logger.info("Starting scrape from %s (limit=%d)", settings.zendesk_base_url, args.limit)
        with ZendeskScraper(settings.zendesk_base_url) as scraper:
            raw_articles = scraper.fetch_articles(limit=args.limit)

        if args.limit == 0 and not raw_articles:
            logger.error("Scrape returned 0 articles; aborting sync to prevent empty run.")
            return 1

        cleaned_articles = [clean_article(raw) for raw in raw_articles]
        logger.info("Cleaned %d articles to Markdown", len(cleaned_articles))

        if not args.skip_save_local:
            for article in cleaned_articles:
                save_markdown(article, settings.articles_dir)
            logger.info("Saved %d Markdown files to %s", len(cleaned_articles), settings.articles_dir)

        store_client = OpenAIVectorStoreClient(settings.api_key)
        report = run_delta_sync(
            cleaned_articles,
            store_client,
            vector_store_id=settings.vector_store_id,
            vector_store_name=settings.vector_store_name,
            max_tokens=settings.chunk_max_tokens,
            overlap_tokens=settings.chunk_overlap_tokens,
            dry_run=args.dry_run,
            prune_deleted=(args.limit == 0),
        )

        exit_code = 0 if report.failed == 0 else 1
        log_report(report)
        payload = write_summary(report, args.summary_path, exit_code)
        publish_run_to_gist(payload)
        return exit_code
    except Exception:
        logger.exception("Sync job failed with unhandled error")
        return 1


if __name__ == "__main__":
    sys.exit(main())
