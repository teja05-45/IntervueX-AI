def test_unconfigured_default_client_raises_llm_error(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    client = client_module._create_default_client()
    with pytest.raises(LLMError, match="GROQ_API_KEY"):
        client.chat("sys", "user")
