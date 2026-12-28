from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

_OPENAI_KEY_RE = re.compile(r"\bsk-(?:proj-|svcacct-|admin-)?[A-Za-z0-9_-]{12,}\b")
_GITHUB_TOKEN_RE = re.compile(
    r"\b(?:(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{12,}|github_pat_[A-Za-z0-9_]{12,})\b"
)
_AUTH_HEADER_RE = re.compile(
    r'(?i)(Authorization\s*[:=]\s*(?:Bearer|Basic)\s+|Bearer\s+)(["\']?)[^\s"\',;]+\2'
)
_KV_SECRET_RE = re.compile(
    r'(?i)(["\']?(?:api[_-]?key|token|secret)["\']?\s*[:=]\s*)(["\']?)[^\s"\',;&}]+\2'
)


def redact_secrets(text: str, *, max_length: int = 500) -> str:
    """Mask common API keys/tokens in error strings and truncate length."""
    masked = _OPENAI_KEY_RE.sub("sk-[REDACTED]", text)
    masked = _GITHUB_TOKEN_RE.sub("[REDACTED_TOKEN]", masked)
    masked = _AUTH_HEADER_RE.sub(r"\1\2[REDACTED]\2", masked)
    masked = _KV_SECRET_RE.sub(r"\1\2[REDACTED]\2", masked)
    if max_length > 0 and len(masked) > max_length:
        return masked[: max_length - 3] + "..." if max_length > 3 else masked[:max_length]
    return masked

DEFAULT_ZENDESK_BASE_URL = "https://support.optisigns.com/api/v2/help_center/en-us"
DEFAULT_VECTOR_STORE_NAME = "kb-articles"
DEFAULT_OPENAI_MODEL = "gpt-6-luna"

# Chunking defaults aligned with OpenAI Vector Store static chunking strategy
DEFAULT_CHUNK_MAX_TOKENS = 800
DEFAULT_CHUNK_OVERLAP_TOKENS = 150

# Verbatim system prompt required by the specification (\u2022 renders as Unicode bullet)
OPTIBOT_SYSTEM_PROMPT = (
    "You are OptiBot, the customer-support bot for OptiSigns.com.\n"
    "\u2022 Tone: helpful, factual, concise.\n"
    "\u2022 Only answer using the uploaded docs.\n"
    "\u2022 Max 5 bullet points; else link to the doc.\n"
    '\u2022 Cite up to 3 "Article URL:" lines per reply.'
)


@dataclass(frozen=True)
class Settings:
    api_key: str
    vector_store_id: str
    vector_store_name: str
    openai_model: str
    zendesk_base_url: str
    articles_dir: Path
    chunk_max_tokens: int = DEFAULT_CHUNK_MAX_TOKENS
    chunk_overlap_tokens: int = DEFAULT_CHUNK_OVERLAP_TOKENS


def load_settings(*, require_api_key: bool = True) -> Settings:
    """Load settings from environment variables (falling back to local .env)."""
    load_dotenv(override=False)

    # Support API_KEY (required Docker contract) with clean OPENAI_API_KEY fallback
    api_key = (os.getenv("API_KEY") or "").strip() or (os.getenv("OPENAI_API_KEY") or "").strip()
    if require_api_key and not api_key:
        raise ValueError(
            "Missing OpenAI API key. Set API_KEY (or OPENAI_API_KEY) in environment or .env."
        )

    return Settings(
        api_key=api_key,
        vector_store_id=os.getenv("VECTOR_STORE_ID", "").strip(),
        vector_store_name=os.getenv("VECTOR_STORE_NAME", DEFAULT_VECTOR_STORE_NAME).strip()
        or DEFAULT_VECTOR_STORE_NAME,
        openai_model=os.getenv("OPENAI_MODEL", DEFAULT_OPENAI_MODEL).strip()
        or DEFAULT_OPENAI_MODEL,
        zendesk_base_url=(
            os.getenv("ZENDESK_BASE_URL", DEFAULT_ZENDESK_BASE_URL).strip()
            or DEFAULT_ZENDESK_BASE_URL
        ).rstrip("/"),
        articles_dir=Path(os.getenv("ARTICLES_DIR", "data/articles").strip() or "data/articles"),
    )
