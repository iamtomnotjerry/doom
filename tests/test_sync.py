from __future__ import annotations

import pytest

import main as cli
from src.cleaner import CleanedArticle, compute_content_hash
from src.sync import plan_delta, run_delta_sync
from src.vector_store import RemoteFileRecord, UploadBatchResult


def _article(article_id: int, body: str) -> CleanedArticle:
    url = f"https://support.optisigns.com/hc/en-us/articles/{article_id}-slug-{article_id}"
    h = compute_content_hash(
        title=f"Title {article_id}",
        html_url=url,
        category="Apps",
        section="Video",
        body_markdown=body,
    )
    return CleanedArticle(
        id=article_id,
        title=f"Title {article_id}",
        slug=f"{article_id}-slug-{article_id}",
        html_url=url,
        updated_at="2026-12-28T00:00:00Z",
        category="Apps",
        section="Video",
        markdown=f"# Title {article_id}\n\nArticle URL: {url}\n\n{body}\n",
        content_hash=h,
    )


class FakeVectorStoreClient:
    def __init__(
        self,
        initial_files: list[RemoteFileRecord] | None = None,
        *,
        fail_ids: set[int] | None = None,
    ) -> None:
        self.files: dict[str, RemoteFileRecord] = {
            f.file_id: f for f in (initial_files or [])
        }
        self.fail_ids = fail_ids or set()
        self.upload_calls: list[list[int]] = []
        self.deleted_ids: list[str] = []
        self._seq = 100

    def ensure_vector_store(self, vector_store_id: str, name: str) -> str:
        return vector_store_id or "vs_fake_123"

    def list_files(self, vector_store_id: str) -> list[RemoteFileRecord]:
        return list(self.files.values())

    def upload_articles(
        self,
        vector_store_id: str,
        articles: list[CleanedArticle],
        *,
        max_tokens: int,
        overlap_tokens: int,
    ) -> UploadBatchResult:
        self.upload_calls.append([a.id for a in articles])
        uploaded: dict[int, str] = {}
        failed: list[int] = []
        for art in articles:
            if art.id in self.fail_ids:
                failed.append(art.id)
                continue
            self._seq += 1
            fid = f"file_{self._seq}"
            uploaded[art.id] = fid
            self.files[fid] = RemoteFileRecord(
                file_id=fid,
                article_id=str(art.id),
                content_hash=art.content_hash,
                slug=art.slug,
                updated_at=art.updated_at,
                status="completed",
                usage_bytes=len(art.markdown.encode("utf-8")),
            )
        return UploadBatchResult(
            uploaded_file_ids=uploaded,
            failed_article_ids=failed,
            batch_completed=len(uploaded),
            batch_failed=len(failed),
        )

    def delete_file(self, vector_store_id: str, file_id: str) -> None:
        self.deleted_ids.append(file_id)
        self.files.pop(file_id, None)

    def get_store_stats(self, vector_store_id: str) -> dict[str, int]:
        completed = [f for f in self.files.values() if f.status == "completed"]
        return {
            "total_files": len(self.files),
            "completed_files": len(completed),
            "failed_files": 0,
            "in_progress_files": 0,
            "usage_bytes": sum(f.usage_bytes for f in completed),
        }


def test_sync_initial_idempotent_and_atomic_update() -> None:
    a1 = _article(1, "Body 1")
    a2 = _article(2, "Body 2")
    store = FakeVectorStoreClient()

    r1 = run_delta_sync(
        [a1, a2],
        store,
        vector_store_id="vs_fake_123",
        vector_store_name="kb-articles",
        max_tokens=800,
        overlap_tokens=150,
    )
    assert (r1.added, r1.updated, r1.skipped, r1.failed) == (2, 0, 0, 0)
    assert r1.files_embedded == 2
    assert r1.total_files_in_store == 2

    r2 = run_delta_sync(
        [a1, a2],
        store,
        vector_store_id="vs_fake_123",
        vector_store_name="kb-articles",
        max_tokens=800,
        overlap_tokens=150,
    )
    assert (r2.added, r2.updated, r2.skipped, r2.failed) == (0, 0, 2, 0)
    assert r2.files_embedded == 0
    assert r2.chunks_embedded == 0

    old_a2_id = next(f.file_id for f in store.files.values() if f.article_id == "2")
    a2_v2 = _article(2, "Body 2 updated!")
    r3 = run_delta_sync(
        [a1, a2_v2],
        store,
        vector_store_id="vs_fake_123",
        vector_store_name="kb-articles",
        max_tokens=800,
        overlap_tokens=150,
    )
    assert (r3.added, r3.updated, r3.skipped, r3.failed, r3.stale_deleted) == (0, 1, 1, 0, 1)
    assert old_a2_id in store.deleted_ids
    assert r3.total_files_in_store == 2


def test_dry_run_makes_no_uploads_or_deletes() -> None:
    a1 = _article(1, "Unchanged")
    a2_v1 = _article(2, "Old")
    a2_v2 = _article(2, "New")
    a3 = _article(3, "Brand new")
    store = FakeVectorStoreClient(
        [
            RemoteFileRecord("f1", "1", a1.content_hash, a1.slug, "", "completed", 10),
            RemoteFileRecord("f2", "2", a2_v1.content_hash, a2_v1.slug, "", "completed", 10),
        ]
    )

    report = run_delta_sync(
        [a1, a2_v2, a3],
        store,
        vector_store_id="vs_fake_123",
        vector_store_name="kb-articles",
        max_tokens=800,
        overlap_tokens=150,
        dry_run=True,
    )
    assert report.dry_run is True
    assert (report.added, report.updated, report.skipped) == (1, 1, 1)
    assert store.upload_calls == []
    assert store.deleted_ids == []


def test_failed_update_preserves_old_remote_file() -> None:
    a1_v1 = _article(1, "Original content")
    old_rec = RemoteFileRecord(
        file_id="file_old_1",
        article_id="1",
        content_hash=a1_v1.content_hash,
        slug=a1_v1.slug,
        updated_at=a1_v1.updated_at,
        status="completed",
        usage_bytes=50,
    )
    store = FakeVectorStoreClient([old_rec], fail_ids={1})

    a1_v2 = _article(1, "New content whose upload fails")
    report = run_delta_sync(
        [a1_v2],
        store,
        vector_store_id="vs_fake_123",
        vector_store_name="kb-articles",
        max_tokens=800,
        overlap_tokens=150,
    )
    assert report.failed == 1
    assert report.updated == 0
    assert "file_old_1" not in store.deleted_ids
    assert "file_old_1" in store.files


def test_plan_delta_cleans_duplicates_failed_and_skips_in_progress() -> None:
    a1 = _article(1, "Same content")
    a2 = _article(2, "In flight")
    remote = [
        RemoteFileRecord("f1_keep", "1", a1.content_hash, a1.slug, "", "completed", 10),
        RemoteFileRecord("f1_dup", "1", a1.content_hash, a1.slug, "", "completed", 10),
        RemoteFileRecord("f_bad", "3", "deadhash", "3-bad", "", "failed", 0),
        RemoteFileRecord("f2_ing", "2", a2.content_hash, a2.slug, "", "in_progress", 0),
    ]
    plan = plan_delta([a1, a1, a2], remote)
    assert [a.id for a in plan.skipped] == [1, 2]
    assert plan.to_add == []
    assert plan.to_update == []
    assert set(plan.cleanup_file_ids) == {"f1_dup", "f_bad"}


def test_cli_validation_missing_key_and_empty_scrape(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(SystemExit):
        cli.parse_args(["--limit", "-5"])

    monkeypatch.setattr("src.config.load_dotenv", lambda **kwargs: False)
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert cli.main(["--dry-run"]) == 1

    monkeypatch.setenv("API_KEY", "sk-test-fake")
    monkeypatch.setattr("src.scraper.ZendeskScraper.fetch_articles", lambda self, limit=0: [])
    assert cli.main(["--dry-run"]) == 1
