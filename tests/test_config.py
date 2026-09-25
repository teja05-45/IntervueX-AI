from __future__ import annotations

from config import _coerce_temperature


def test_temperature_default_when_missing():
    assert _coerce_temperature(None) == 0.2


def test_temperature_parses_valid_value():
    assert _coerce_temperature("0.7") == pytest.approx(0.7)


import pytest  # noqa: E402


def test_temperature_invalid_falls_back():
    assert _coerce_temperature("hot") == 0.2


def test_temperature_clamped_high():
    assert _coerce_temperature("10") == 2.0


def test_temperature_clamped_low():
    assert _coerce_temperature("-3") == 0.0


def test_llm_config_defaults(monkeypatch):
    import importlib
    import config

    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("LLM_TEMPERATURE", raising=False)
    importlib.reload(config)
    assert config.llm_config.provider == "groq"
    assert config.llm_config.temperature == 0.2
    assert config.llm_config.timeout > 0


def test_llm_config_provider_override(monkeypatch):
    import importlib
    import config

    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("LLM_TEMPERATURE", "1.5")
    importlib.reload(config)
    assert config.llm_config.provider == "ollama"
    assert config.llm_config.temperature == 1.5
