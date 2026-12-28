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
        body_markdown=body,
    )


class FakeVectorStoreClient:
    def __init__(
        self,
        initial_files: list[RemoteFileRecord] | None = None,
        *,
        fail_ids: set[int] | None = None,
        store_exists: bool = True,
    ) -> None:
        self.files: dict[str, RemoteFileRecord] = {
            f.file_id: f for f in (initial_files or [])
        }
        self.fail_ids = fail_ids or set()
        self.store_exists = store_exists
        self.created_stores: list[str] = []
        self.upload_calls: list[list[int]] = []
        self.deleted_ids: list[str] = []
        self._seq = 100

    def ensure_vector_store(
        self,
        vector_store_id: str,
        name: str,
        *,
        allow_create: bool = True,
    ) -> str | None:
        if vector_store_id:
            return vector_store_id
        if self.store_exists:
            return "vs_fake_123"
        if not allow_create:
            return None
        self.created_stores.append(name)
        self.store_exists = True
        return "vs_fake_created"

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
    assert r2.estimated_chunks_embedded == 0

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


def test_dry_run_never_creates_store_or_mutates() -> None:
    store = FakeVectorStoreClient(store_exists=False)
    report = run_delta_sync(
        [_article(1, "New doc")],
        store,
        vector_store_id="",
        vector_store_name="kb-articles",
        max_tokens=800,
        overlap_tokens=150,
        dry_run=True,
    )
    assert report.dry_run is True
    assert report.vector_store_id == ""
    assert report.added == 1
    assert report.files_embedded == 0
    assert report.estimated_chunks_embedded == 0
    assert store.created_stores == []
    assert store.upload_calls == []
    assert store.deleted_ids == []


def test_failed_update_preserves_old_remote_file() -> None:
    a1_v1 = _article(1, "Original content")
    old_rec = RemoteFileRecord("file_old_1", "1", a1_v1.content_hash, a1_v1.slug, "", "completed", 50)
    store = FakeVectorStoreClient([old_rec], fail_ids={1})

    report = run_delta_sync(
        [_article(1, "New content whose upload fails")],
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


def test_prune_deleted_respects_blast_radius_guard() -> None:
    arts = [_article(i, f"Body {i}") for i in range(1, 11)]
    remote = [
        RemoteFileRecord(f"f{a.id}", str(a.id), a.content_hash, a.slug, "", "completed", 10)
        for a in arts
    ]
    # 1 of 10 deleted (10% <= 20% cap) -> allowed to prune
    plan_safe = plan_delta(arts[:-1], remote, prune_deleted=True, max_delete_ratio=0.20)
    assert plan_safe.deleted_upstream_ids == ["f10"]
    assert "f10" in plan_safe.cleanup_file_ids

    # 5 of 10 missing (50% > 20% cap) -> blast-radius guard blocks deletion!
    plan_blocked = plan_delta(arts[:5], remote, prune_deleted=True, max_delete_ratio=0.20)
    assert plan_blocked.deleted_upstream_ids == []
    assert plan_blocked.cleanup_file_ids == []


def test_plan_delta_cleans_duplicates_failed_and_stale_in_progress() -> None:
    a1 = _article(1, "Same content")
    a2 = _article(2, "In flight same")
    a3_new = _article(3, "New version")
    remote = [
        RemoteFileRecord("f1_keep", "1", a1.content_hash, a1.slug, "", "completed", 10),
        RemoteFileRecord("f1_dup", "1", a1.content_hash, a1.slug, "", "completed", 10),
        RemoteFileRecord("f_bad", "9", "deadhash", "9-bad", "", "failed", 0),
        RemoteFileRecord("f2_ing", "2", a2.content_hash, a2.slug, "", "in_progress", 0),
        RemoteFileRecord("f3_old_ing", "3", "old_hash", a3_new.slug, "", "in_progress", 0),
    ]
    plan = plan_delta([a1, a1, a2, a3_new], remote)
    assert [a.id for a in plan.skipped] == [1, 2]
    assert [a.id for a in plan.to_add] == [3]
    assert plan.replace_old_files[3] == ["f3_old_ing"]
    assert set(plan.cleanup_file_ids) == {"f1_dup", "f_bad"}


def test_cli_validation_missing_key_and_empty_scrape(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    import json

    with pytest.raises(SystemExit):
        cli.parse_args(["--limit", "-5"])

    monkeypatch.setattr("src.config.load_dotenv", lambda **kwargs: False)
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("LOG_GIST_ID", raising=False)
    monkeypatch.delenv("LOG_GIST_TOKEN", raising=False)
    assert cli.main(["--dry-run"]) == 1

    gist_calls: list[dict[str, object]] = []
    monkeypatch.setattr(cli, "publish_run_to_gist", lambda p: gist_calls.append(p))
    monkeypatch.setenv("API_KEY", "sk-test-fake")
    monkeypatch.setattr("src.scraper.ZendeskScraper.fetch_articles", lambda self, limit=0: [])
    summary_file = tmp_path / "empty_summary.json"
    assert cli.main(["--dry-run", "--summary-path", str(summary_file)]) == 1
    assert gist_calls == []
    data = json.loads(summary_file.read_text(encoding="utf-8"))
    assert data["dry_run"] is True


def test_cli_aborts_on_all_empty_cleaned_bodies_and_redacts_crash_errors(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    import json

    from src.scraper import RawArticle

    monkeypatch.setattr("src.config.load_dotenv", lambda **kwargs: False)
    monkeypatch.delenv("LOG_GIST_ID", raising=False)
    monkeypatch.delenv("LOG_GIST_TOKEN", raising=False)
    monkeypatch.setenv("API_KEY", "sk-test-fake")
    gist_calls: list[dict[str, object]] = []
    monkeypatch.setattr(cli, "publish_run_to_gist", lambda p: gist_calls.append(p))

    noise_raw = RawArticle(
        id=1,
        title="Only Noise",
        slug="1-only-noise",
        html_url="https://support.optisigns.com/hc/en-us/articles/1-only-noise",
        body_html="<nav>Menu</nav><script>x()</script>",
        updated_at="2026-12-28T00:00:00Z",
        edited_at="2026-12-28T00:00:00Z",
        category="Apps",
        section="Video",
        labels=(),
    )
    monkeypatch.setattr("src.scraper.ZendeskScraper.fetch_articles", lambda self, limit=0: [noise_raw])
    s1 = tmp_path / "empty_clean.json"
    assert cli.main(["--dry-run", "--summary-path", str(s1)]) == 1
    assert gist_calls == []
    assert "empty bodies" in json.loads(s1.read_text(encoding="utf-8"))["error"]

    def boom_fetch(self, limit=0):
        raise RuntimeError("Upstream failed with sk-proj-secret1234567890")

    monkeypatch.setattr("src.scraper.ZendeskScraper.fetch_articles", boom_fetch)
    s2 = tmp_path / "crash.json"
    assert cli.main(["--dry-run", "--summary-path", str(s2)]) == 1
    err = json.loads(s2.read_text(encoding="utf-8"))["error"]
    assert "secret1234567890" not in err
    assert "sk-[REDACTED]" in err
