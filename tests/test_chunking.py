from __future__ import annotations

import pytest

from src.chunking import (
    build_openai_chunking_strategy,
    count_tokens,
    estimate_chunk_count,
)


@pytest.mark.parametrize(
    ("tokens", "expected_chunks"),
    [
        (0, 0),
        (1, 1),
        (800, 1),
        (801, 2),
        (1450, 2),
        (1451, 3),
        (2076, 3),
    ],
)
def test_estimate_chunk_count_boundaries(tokens: int, expected_chunks: int) -> None:
    assert estimate_chunk_count(tokens, max_tokens=800, overlap_tokens=150) == expected_chunks


def test_invalid_chunk_params_raise() -> None:
    with pytest.raises(ValueError):
        build_openai_chunking_strategy(99, 10)
    with pytest.raises(ValueError):
        build_openai_chunking_strategy(4097, 10)
    with pytest.raises(ValueError):
        build_openai_chunking_strategy(800, 401)
    with pytest.raises(ValueError):
        build_openai_chunking_strategy(800, -1)


def test_build_openai_chunking_strategy_schema() -> None:
    assert build_openai_chunking_strategy(800, 150) == {
        "type": "static",
        "static": {
            "max_chunk_size_tokens": 800,
            "chunk_overlap_tokens": 150,
        },
    }


def test_count_tokens_handles_special_token_literals_safely() -> None:
    assert count_tokens("") == 0
    assert count_tokens("Prompt contains <|endoftext|> and <|fim_prefix|> safely.") > 0
