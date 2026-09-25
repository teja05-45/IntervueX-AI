from __future__ import annotations

import pytest

import llm_client.client as client_module
from llm_client import LLMError
from llm_client.client import LLMClient, _coerce_json_object, parse_llm_json


def test_parse_llm_json_plain_object():
    assert parse_llm_json('{"a": 1}') == {"a": 1}


def test_parse_llm_json_with_prose_wrapper():
    text = 'Here is the JSON you asked for:\n{"a": 1}\nHope that helps!'
    assert parse_llm_json(text) == {"a": 1}


def test_parse_llm_json_with_code_fence():
    text = '```json\n{"a": 1}\n```'
    assert parse_llm_json(text) == {"a": 1}


def test_parse_llm_json_invalid_raises_llm_error():
    with pytest.raises(LLMError):
        parse_llm_json("definitely not json")


def test_parse_llm_json_non_object_raises_llm_error():
    with pytest.raises(LLMError):
        parse_llm_json("[1, 2, 3]")


def test_coerce_json_object_strips_noise():
    assert _coerce_json_object('x {"a": 1} y') == '{"a": 1}'


def test_unknown_provider_rejected():
    with pytest.raises(LLMError):
        LLMClient(provider="does-not-exist")


def test_groq_without_api_key_raises_llm_error(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(LLMError, match="GROQ_API_KEY"):
        LLMClient(provider="groq")


def test_groq_with_api_key_builds_backend(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")

    class FakeGroq:
        def __init__(self, api_key=None, timeout=None):
            self.api_key = api_key
            self.timeout = timeout

    import groq

    monkeypatch.setattr(groq, "Groq", FakeGroq)
    client = LLMClient(provider="groq")
    assert client._backend.api_key == "test-key"
    assert client.timeout == client_module.llm_config.timeout


def test_ollama_backend_uses_local_base_url(monkeypatch):
    class FakeOpenAI:
        def __init__(self, base_url=None, api_key=None, timeout=None):
            self.base_url = base_url

    import openai

    monkeypatch.setattr(openai, "OpenAI", FakeOpenAI)
    client = LLMClient(provider="ollama")
    assert client._backend.base_url.startswith("http://localhost:11434")
    assert client._backend.base_url.endswith("/v1")


def _make_backend(create_behavior):
    """Build a backend double: create_behavior(**kwargs) -> response."""
    class Completions:
        def create(self, **kwargs):
            return create_behavior(**kwargs)

    class ChatNamespace:
        completions = Completions()

    class Backend:
        pass

    Backend.chat = ChatNamespace()
    return Backend()


def test_chat_maps_provider_errors_to_llm_error(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")

    def fail(**kwargs):
        raise ConnectionError("network down")

    client = LLMClient(provider="groq")
    client._backend = _make_backend(fail)
    with pytest.raises(LLMError, match="network down"):
        client.chat("sys", "user")


def test_chat_extracts_message_content(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")

    def respond(**kwargs):
        msg = type("Msg", (), {"content": "hello"})()
        choice = type("Choice", (), {"message": msg})()
        return type("Resp", (), {"choices": [choice]})()

    client = LLMClient(provider="groq")
    client._backend = _make_backend(respond)
    assert client.chat("sys", "user") == "hello"


def test_chat_handles_none_content(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")

    def respond(**kwargs):
        msg = type("Msg", (), {"content": None})()
        choice = type("Choice", (), {"message": msg})()
        return type("Resp", (), {"choices": [choice]})()

    client = LLMClient(provider="groq")
    client._backend = _make_backend(respond)
    assert client.chat("sys", "user") == ""


def test_unconfigured_default_client_raises_llm_error(monkeypatch):
    from llm_client.client import _create_default_client

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    client = _create_default_client()
    with pytest.raises(LLMError, match="GROQ_API_KEY"):
        client.chat("sys", "user")
