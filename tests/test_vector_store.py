from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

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
    )


def test_build_file_attributes_truncates_long_values() -> None:
    art = _sample_article(1, slug="x" * 700)
    attrs = build_file_attributes(art)
    assert attrs["article_id"] == "1"
    assert len(attrs["slug"]) == MAX_ATTR_VALUE_LEN
    assert len(attrs["html_url"]) <= MAX_ATTR_VALUE_LEN


def test_ensure_vector_store_reuses_active_and_rejects_expired() -> None:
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
    assert created_calls == []

    with pytest.raises(RuntimeError, match="expired"):
        client.ensure_vector_store("vs_old_exp", "kb-articles")


def test_upload_articles_sets_per_file_chunking_and_prunes_cancelled() -> None:
    captured_batch_files: list[dict[str, Any]] = []
    deleted_vs_files: list[str] = []
    deleted_raw_files: list[str] = []
    seq = {"n": 0}

    def fake_file_create(*, file: Any, purpose: str) -> SimpleNamespace:
        seq["n"] += 1
        return SimpleNamespace(id=f"file_{seq['n']}")

    def fake_create_and_poll(*, vector_store_id: str, files: list[dict[str, Any]]) -> SimpleNamespace:
        captured_batch_files.extend(files)
        return SimpleNamespace(
            id="vsfb_1",
            status="completed",
            file_counts=SimpleNamespace(completed=1, failed=0, cancelled=1, total=2),
        )

    def fake_list_batch_files(*, batch_id: str, vector_store_id: str, filter: str, limit: int) -> list[Any]:
        if filter == "cancelled":
            return [SimpleNamespace(id="file_2", last_error="cancelled_by_server")]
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
                create_and_poll=fake_create_and_poll,
                list_files=fake_list_batch_files,
            ),
        ),
    )

    client = OpenAIVectorStoreClient(client=mock_openai)
    a1 = _sample_article(101, slug="101-ok")
    a2 = _sample_article(102, slug="102-cancelled")
    result = client.upload_articles(
        "vs_1",
        [a1, a2],
        max_tokens=800,
        overlap_tokens=150,
        max_workers=1,
    )

    assert len(captured_batch_files) == 2
    assert all("attributes" in item and "chunking_strategy" in item for item in captured_batch_files)
    assert captured_batch_files[0]["chunking_strategy"]["static"]["max_chunk_size_tokens"] == 800
    assert result.uploaded_file_ids == {101: "file_1"}
    assert result.failed_article_ids == [102]
    assert result.batch_completed == 1
    assert result.batch_failed == 1
    assert deleted_vs_files == ["file_2"]
    assert deleted_raw_files == ["file_2"]
