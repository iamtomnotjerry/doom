from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import tiktoken

# Client-side token estimator aligned with OpenAI Vector Store static chunking config
DEFAULT_ENCODING_NAME = "cl100k_base"
MIN_CHUNK_TOKENS = 100
MAX_CHUNK_TOKENS = 4096


@dataclass(frozen=True)
class ChunkStats:
    tokens: int
    chunks: int


@lru_cache(maxsize=2)
def _get_encoding(name: str = DEFAULT_ENCODING_NAME) -> tiktoken.Encoding:
    return tiktoken.get_encoding(name)


def validate_chunk_params(max_tokens: int, overlap_tokens: int) -> None:
    """Validate parameters against OpenAI static chunking strategy constraints."""
    if (
        isinstance(max_tokens, bool)
        or isinstance(overlap_tokens, bool)
        or not isinstance(max_tokens, int)
        or not isinstance(overlap_tokens, int)
    ):
        raise ValueError("Chunk parameters must be integers, not booleans or floats.")
    if not (MIN_CHUNK_TOKENS <= max_tokens <= MAX_CHUNK_TOKENS):
        raise ValueError(
            f"max_tokens must be between {MIN_CHUNK_TOKENS} and {MAX_CHUNK_TOKENS}, got {max_tokens}"
        )
    max_overlap = max_tokens // 2
    if not (0 <= overlap_tokens <= max_overlap):
        raise ValueError(
            f"overlap_tokens must be between 0 and {max_overlap}, got {overlap_tokens}"
        )


def build_openai_chunking_strategy(max_tokens: int, overlap_tokens: int) -> dict[str, Any]:
    """Build the OpenAI Vector Store `static` chunking_strategy payload."""
    validate_chunk_params(max_tokens, overlap_tokens)
    return {
        "type": "static",
        "static": {
            "max_chunk_size_tokens": max_tokens,
            "chunk_overlap_tokens": overlap_tokens,
        },
    }


def count_tokens(text: str, encoding_name: str = DEFAULT_ENCODING_NAME) -> int:
    """Count tokens in text using OpenAI's tiktoken tokenizer (special token literals allowed)."""
    if not text:
        return 0
    return len(_get_encoding(encoding_name).encode(text, disallowed_special=()))


def estimate_chunk_count(token_count: int, max_tokens: int, overlap_tokens: int) -> int:
    """Estimate chunk count using a client-side sliding window matching static chunking params."""
    validate_chunk_params(max_tokens, overlap_tokens)
    if isinstance(token_count, bool) or not isinstance(token_count, int) or token_count < 0:
        raise ValueError(f"token_count must be a non-negative integer, got {token_count!r}")
    if token_count == 0:
        return 0
    if token_count <= max_tokens:
        return 1
    step = max_tokens - overlap_tokens
    return 1 + math.ceil((token_count - max_tokens) / step)


def analyze_markdown_chunks(
    markdown: str,
    *,
    max_tokens: int,
    overlap_tokens: int,
) -> ChunkStats:
    """Return token count and client-side estimated chunk count for a Markdown document."""
    tokens = count_tokens(markdown)
    chunks = estimate_chunk_count(tokens, max_tokens, overlap_tokens)
    return ChunkStats(tokens=tokens, chunks=chunks)
