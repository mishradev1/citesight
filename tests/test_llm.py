from citesight.config import Settings
from citesight.llm import StubClient, get_llm_client


def test_no_key_falls_back_to_stub():
    settings = Settings(llm_provider="gemini", google_api_key=None, anthropic_api_key=None)
    assert settings.active_provider == "stub"
    assert settings.has_llm is False
    assert isinstance(get_llm_client(settings), StubClient)


def test_stub_client_runs_offline():
    out = StubClient().complete("system", "Question: hello")
    assert "stub answer" in out and "hello" in out


def test_active_provider_selection():
    assert Settings(llm_provider="gemini", google_api_key="x").active_provider == "gemini"
    assert Settings(llm_provider="anthropic", anthropic_api_key="x").active_provider == "anthropic"
    # provider set to gemini but only an anthropic key present -> not callable
    assert Settings(llm_provider="gemini", anthropic_api_key="x").active_provider == "stub"
