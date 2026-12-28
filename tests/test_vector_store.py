from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from openai import NotFoundError

from src.cleaner import CleanedArticle
from src.vector_store import (
    MAX_ATTR_VALUE_LEN,
    OpenAIVectorStoreClient,
    build_file_attributes,
)


def _sample_article(article_id: int, *, slug: str = "sample-slug") -> CleanedArticle:
    return CleanedArticle(
        id=article_id,
        title=f"Title {article_id}",
        slug=slug,
        html_url=f"https://support.optisigns.com/hc/en-us/articles/{article_id}-{slug}",
        updated_at="2026-12-28T00:00:00Z",
        category="Apps",
        section="Video",
        markdown=f"# Title {article_id}\n\nHello body.\n",
        content_hash=f"hash_{article_id}",
        body_markdown="Hello body.",
    )


def test_build_file_attributes_includes_metadata_and_truncates() -> None:
    art = _sample_article(1, slug="x" * 700)
    attrs = build_file_attributes(art)
    assert attrs["article_id"] == "1"
    assert attrs["title"] == "Title 1"
    assert attrs["section"] == "Video"
    assert len(attrs["slug"]) == MAX_ATTR_VALUE_LEN
    assert len(attrs["html_url"]) == MAX_ATTR_VALUE_LEN


def test_ensure_vector_store_reuses_respects_allow_create_and_rejects_expired() -> None:
    stores = [
        SimpleNamespace(id="vs_old_exp", name="kb-articles", status="expired"),
        SimpleNamespace(id="vs_live_1", name="kb-articles", status="completed"),
    ]
    created_calls: list[str] = []

    mock_openai = SimpleNamespace(
        vector_stores=SimpleNamespace(
            retrieve=lambda vs_id: next(s for s in stores if s.id == vs_id),
            list=lambda limit=100: stores,
            create=lambda name: (created_calls.append(name) or SimpleNamespace(id="vs_new", name=name)),
        )
    )

    client = OpenAIVectorStoreClient(client=mock_openai)
    assert client.ensure_vector_store("", "kb-articles") == "vs_live_1"
    assert client.ensure_vector_store("", "brand-new-store", allow_create=False) is None
    assert created_calls == []

    with pytest.raises(RuntimeError, match="expired"):
        client.ensure_vector_store("vs_old_exp", "kb-articles")


def test_upload_articles_sets_per_file_chunking_and_prunes_non_completed() -> None:
    captured_batch_files: list[dict[str, Any]] = []
    deleted_vs_files: list[str] = []
    deleted_raw_files: list[str] = []
    seq = {"n": 0}

    def fake_file_create(*, file: Any, purpose: str) -> SimpleNamespace:
        seq["n"] += 1
        return SimpleNamespace(id=f"file_{seq['n']}")

    def fake_batch_create(*, vector_store_id: str, files: list[dict[str, Any]]) -> SimpleNamespace:
        captured_batch_files.extend(files)
        return SimpleNamespace(id="vsfb_1")

    def fake_batch_retrieve(*, batch_id: str, vector_store_id: str) -> SimpleNamespace:
        return SimpleNamespace(
            id=batch_id,
            status="completed",
            file_counts=SimpleNamespace(completed=1, failed=0, cancelled=1, total=2),
        )

    def fake_list_batch_files(*, batch_id: str, vector_store_id: str, filter: str, limit: int) -> list[Any]:
        if filter == "completed":
            return [SimpleNamespace(id="file_1")]
        return []

    mock_openai = SimpleNamespace(
        files=SimpleNamespace(
            create=fake_file_create,
            delete=lambda file_id: deleted_raw_files.append(file_id),
        ),
        vector_stores=SimpleNamespace(
            files=SimpleNamespace(
                delete=lambda file_id, vector_store_id: deleted_vs_files.append(file_id),
            ),
            file_batches=SimpleNamespace(
                create=fake_batch_create,
                retrieve=fake_batch_retrieve,
                cancel=lambda batch_id, vector_store_id: None,
                list_files=fake_list_batch_files,
            ),
        ),
    )

    client = OpenAIVectorStoreClient(client=mock_openai)
    result = client.upload_articles(
        "vs_1",
        [_sample_article(101, slug="101-ok"), _sample_article(102, slug="102-cancelled")],
        max_tokens=800,
        overlap_tokens=150,
        max_workers=1,
    )

    assert len(captured_batch_files) == 2
    assert all("attributes" in item and "chunking_strategy" in item for item in captured_batch_files)
    assert result.uploaded_file_ids == {101: "file_1"}
    assert result.failed_article_ids == [102]
    assert deleted_vs_files == ["file_2"]
    assert deleted_raw_files == ["file_2"]


def test_upload_articles_cleans_orphans_on_batch_timeout_and_delete_ignores_404() -> None:
    cancelled_batches: list[str] = []
    deleted_raw_files: list[str] = []

    mock_openai = SimpleNamespace(
        files=SimpleNamespace(
            create=lambda file, purpose: SimpleNamespace(id="file_orphan_1"),
            delete=lambda file_id: deleted_raw_files.append(file_id),
        ),
        vector_stores=SimpleNamespace(
            files=SimpleNamespace(
                delete=lambda file_id, vector_store_id: (_ for _ in ()).throw(
                    NotFoundError("gone", response=httpx.Response(404, request=httpx.Request("DELETE", "https://api.openai.com/x")), body=None)
                ),
                list=lambda vector_store_id, limit=100: [
                    SimpleNamespace(
                        id="file_existing",
                        status="completed",
                        usage_bytes=123,
                        attributes={"article_id": "9", "content_hash": "h9", "slug": "9-s", "updated_at": "2026-12-28Z"},
                    )
                ],
            ),
            retrieve=lambda vs_id: SimpleNamespace(
                file_counts=SimpleNamespace(total=1, completed=1, failed=0, in_progress=0),
                usage_bytes=123,
            ),
            file_batches=SimpleNamespace(
                create=lambda vector_store_id, files: SimpleNamespace(id="vsfb_stuck"),
                retrieve=lambda batch_id, vector_store_id: SimpleNamespace(
                    id=batch_id,
                    status="in_progress",
                    file_counts=SimpleNamespace(completed=0, failed=0, cancelled=0, total=1),
                ),
                cancel=lambda batch_id, vector_store_id: cancelled_batches.append(batch_id),
                list_files=lambda **kwargs: [],
            ),
        ),
    )

    client = OpenAIVectorStoreClient(client=mock_openai)
    res = client.upload_articles(
        "vs_1",
        [_sample_article(7)],
        max_tokens=800,
        overlap_tokens=150,
        max_workers=1,
        poll_interval_seconds=0.0,
        max_poll_seconds=0.0,
    )
    assert res.uploaded_file_ids == {}
    assert res.failed_article_ids == [7]
    assert cancelled_batches == ["vsfb_stuck"]
    assert deleted_raw_files == ["file_orphan_1"]

    # delete_file tolerates 404 on vector_stores.files.delete and still deletes raw file
    client.delete_file("vs_1", "file_404")
    assert "file_404" in deleted_raw_files
    assert len(client.list_files("vs_1")) == 1
    assert client.get_store_stats("vs_1")["usage_bytes"] == 123


def test_upload_articles_cancels_and_detaches_on_non_timeout_error_and_validates_params() -> None:
    cancelled_batches: list[str] = []
    deleted_vs_files: list[str] = []
    deleted_raw_files: list[str] = []

    def boom_retrieve(*, batch_id: str, vector_store_id: str) -> Any:
        raise RuntimeError("transient 500 during poll")

    mock_openai = SimpleNamespace(
        files=SimpleNamespace(
            create=lambda file, purpose: SimpleNamespace(id="file_boom_1"),
            delete=lambda file_id: deleted_raw_files.append(file_id),
        ),
        vector_stores=SimpleNamespace(
            files=SimpleNamespace(
                delete=lambda file_id, vector_store_id: deleted_vs_files.append(file_id),
            ),
            file_batches=SimpleNamespace(
                create=lambda vector_store_id, files: SimpleNamespace(id="vsfb_boom"),
                retrieve=boom_retrieve,
                cancel=lambda batch_id, vector_store_id: cancelled_batches.append(batch_id),
                list_files=lambda **kwargs: [],
            ),
        ),
    )

    client = OpenAIVectorStoreClient(client=mock_openai)
    with pytest.raises(ValueError, match="batch_size"):
        client.upload_articles("vs_1", [], max_tokens=800, overlap_tokens=150, batch_size=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="batch_size"):
        client.upload_articles("vs_1", [], max_tokens=800, overlap_tokens=150, batch_size=1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_workers"):
        client.upload_articles("vs_1", [], max_tokens=800, overlap_tokens=150, max_workers=0)

    res = client.upload_articles(
        "vs_1",
        [_sample_article(99)],
        max_tokens=800,
        overlap_tokens=150,
        max_workers=1,
    )
    assert res.failed_article_ids == [99]
    assert cancelled_batches == ["vsfb_boom"]
    assert deleted_vs_files == ["file_boom_1"]
    assert deleted_raw_files == ["file_boom_1"]
