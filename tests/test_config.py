from __future__ import annotations

import pytest

from src.config import OPTIBOT_SYSTEM_PROMPT, load_settings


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
