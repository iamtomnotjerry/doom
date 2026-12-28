from __future__ import annotations

import pytest

from src.config import (
    DEFAULT_ZENDESK_BASE_URL,
    OPTIBOT_SYSTEM_PROMPT,
    load_settings,
    redact_secrets,
)


def test_system_prompt_matches_verbatim_spec() -> None:
    expected = (
        "You are OptiBot, the customer-support bot for OptiSigns.com.\n"
        "\u2022 Tone: helpful, factual, concise.\n"
        "\u2022 Only answer using the uploaded docs.\n"
        "\u2022 Max 5 bullet points; else link to the doc.\n"
        '\u2022 Cite up to 3 "Article URL:" lines per reply.'
    )
    assert OPTIBOT_SYSTEM_PROMPT == expected


def test_load_settings_whitespace_api_key_falls_back_to_openai_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("src.config.load_dotenv", lambda **kwargs: False)
    monkeypatch.setenv("API_KEY", "   ")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fallback-key")
    settings = load_settings(require_api_key=True)
    assert settings.api_key == "sk-fallback-key"


def test_load_settings_optional_vs_required_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("src.config.load_dotenv", lambda **kwargs: False)
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    assert load_settings(require_api_key=False).api_key == ""
    with pytest.raises(ValueError, match="Missing OpenAI API key"):
        load_settings(require_api_key=True)


def test_load_settings_whitespace_paths_and_url_fall_back_to_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("src.config.load_dotenv", lambda **kwargs: False)
    monkeypatch.setenv("ZENDESK_BASE_URL", "   ")
    monkeypatch.setenv("ARTICLES_DIR", "   ")
    settings = load_settings(require_api_key=False)
    assert settings.zendesk_base_url == DEFAULT_ZENDESK_BASE_URL
    assert str(settings.articles_dir).replace("\\", "/") == "data/articles"


def test_redact_secrets_masks_tokens_and_truncates() -> None:
    raw = (
        "Failed with sk-proj-1234567890abcdef and ghp_ABCDEF1234567890 "
        "and github_pat_11ABCDEF123456_xyz Bearer topsecret123 api_key=mysecretval"
    )
    redacted = redact_secrets(raw)
    assert "1234567890abcdef" not in redacted
    assert "ghp_ABCDEF1234567890" not in redacted
    assert "github_pat_11ABCDEF123456_xyz" not in redacted
    assert "topsecret123" not in redacted
    assert "mysecretval" not in redacted
    assert "sk-[REDACTED]" in redacted
    assert "[REDACTED_TOKEN]" in redacted
    assert "Bearer [REDACTED]" in redacted
    assert "api_key=[REDACTED]" in redacted

    truncated = redact_secrets("x" * 100, max_length=20)
    assert len(truncated) == 20
    assert truncated.endswith("...")
