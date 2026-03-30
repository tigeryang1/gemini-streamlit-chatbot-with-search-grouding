from types import SimpleNamespace

from app import (
    build_grounded_prompt,
    extract_grounding_metadata,
    get_available_models,
    get_available_search_grounding_models,
    get_default_search_grounding_model,
    parse_grounding_model_chain,
    is_grounding_limit_error,
    invoke_with_model_fallback,
    invoke_with_search_grounding,
    is_model_limit_error,
    normalize_model_name,
    parse_model_chain,
)


def test_get_available_models_uses_env(monkeypatch) -> None:
    monkeypatch.setenv(
        "GEMINI_AVAILABLE_MODELS",
        "Gemini 3.1 Flash Lite,Gemini 3 Flash,Gemini 2.5 Flash,Gemini 2.5 Flash Lite",
    )
    assert get_available_models() == [
        "Gemini 3.1 Flash Lite",
        "Gemini 3 Flash",
        "Gemini 2.5 Flash",
        "Gemini 2.5 Flash Lite",
    ]


def test_parse_model_chain_deduplicates_primary_and_fallbacks() -> None:
    chain = parse_model_chain(
        "Gemini 3.1 Flash Lite",
        ["Gemini 3 Flash", "Gemini 3.1 Flash Lite", "Gemini 2.5 Flash"],
    )
    assert chain == [
        "Gemini 3.1 Flash Lite",
        "Gemini 3 Flash",
        "Gemini 2.5 Flash",
        "Gemini 2.5 Flash Lite",
    ]


def test_is_model_limit_error_matches_quota_signals() -> None:
    assert is_model_limit_error(Exception("429 RESOURCE_EXHAUSTED: quota exceeded")) is True
    assert is_model_limit_error(Exception("400 INVALID_ARGUMENT: unexpected model name format")) is True
    assert is_model_limit_error(Exception("Invalid API key")) is False


def test_normalize_model_name_maps_known_display_labels() -> None:
    assert normalize_model_name("Gemini 3.1 Flash Lite") == "gemini-3.1-flash-lite-preview"
    assert normalize_model_name("Gemini 3 Flash") == "gemini-3-flash-preview"
    assert normalize_model_name("Gemini 2.5 Flash") == "gemini-2.5-flash"
    assert normalize_model_name("Gemini 2.5 Flash Lite") == "gemini-2.5-flash-lite"


def test_invoke_with_model_fallback_switches_on_limit_error(monkeypatch) -> None:
    attempts: list[str] = []

    def fake_build_llm(model_name: str, temperature: float):
        class FakeLlm:
            def invoke(self, messages):
                attempts.append(model_name)
                if model_name == "Gemini 3.1 Flash Lite":
                    raise Exception("429 RESOURCE_EXHAUSTED: quota exceeded")
                return SimpleNamespace(content=f"response from {model_name}")

        return FakeLlm()

    monkeypatch.setattr("llm.build_llm", fake_build_llm)
    response, used_model, errors = invoke_with_model_fallback(
        messages=["hello"],
        model_chain=["Gemini 3.1 Flash Lite", "Gemini 3 Flash"],
        temperature=0.2,
    )

    assert attempts == ["Gemini 3.1 Flash Lite", "Gemini 3 Flash"]
    assert used_model == "Gemini 3 Flash"
    assert response.content == "response from Gemini 3 Flash"
    assert len(errors) == 1


def test_get_available_search_grounding_models_uses_env(monkeypatch) -> None:
    monkeypatch.setenv(
        "GEMINI_SEARCH_GROUNDING_MODELS",
        "gemini-2.5-flash,gemini-2.5-flash-lite",
    )
    assert get_available_search_grounding_models() == [
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
    ]


def test_get_default_search_grounding_model_uses_env(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_SEARCH_GROUNDING_MODEL", "gemini-2.5-flash-lite")
    assert get_default_search_grounding_model() == "gemini-2.5-flash-lite"


def test_parse_grounding_model_chain_deduplicates_primary_and_fallbacks() -> None:
    chain = parse_grounding_model_chain(
        "gemini-2.5-flash",
        ["gemini-2.5-flash-lite", "gemini-2.5-flash"],
    )
    assert chain == ["gemini-2.5-flash", "gemini-2.5-flash-lite"]


def test_is_grounding_limit_error_matches_quota_signals() -> None:
    assert is_grounding_limit_error(Exception("429 RESOURCE_EXHAUSTED: quota exceeded")) is True
    assert is_grounding_limit_error(Exception("400 INVALID_ARGUMENT: unexpected model name format")) is True
    assert is_grounding_limit_error(Exception("Invalid API key")) is False


def test_build_grounded_prompt_includes_history() -> None:
    prompt = build_grounded_prompt(
        history=[("user", "Who is Acme?"), ("assistant", "Acme is a customer.")],
        prompt="What is new with Acme?",
    )
    assert "Conversation history:" in prompt
    assert "What is new with Acme?" in prompt


def test_extract_grounding_metadata_returns_queries_and_sources() -> None:
    web = SimpleNamespace(title="Acme News", uri="https://example.com/acme", domain="example.com")
    chunk = SimpleNamespace(web=web)
    metadata = SimpleNamespace(
        web_search_queries=["acme latest news"],
        grounding_chunks=[chunk],
    )
    response = SimpleNamespace(candidates=[SimpleNamespace(grounding_metadata=metadata)])

    queries, sources = extract_grounding_metadata(response)

    assert queries == ["acme latest news"]
    assert sources == [
        {
            "title": "Acme News",
            "uri": "https://example.com/acme",
            "domain": "example.com",
        }
    ]


def test_invoke_with_search_grounding_uses_google_search_tool(monkeypatch) -> None:
    captured: dict[str, object] = {}

    class FakeModels:
        def generate_content(self, *, model, contents, config):
            captured.setdefault("models", []).append(model)
            captured["contents"] = contents
            captured["config"] = config
            web = SimpleNamespace(title="Acme News", uri="https://example.com/acme", domain="example.com")
            chunk = SimpleNamespace(web=web)
            metadata = SimpleNamespace(
                web_search_queries=["acme latest news"],
                grounding_chunks=[chunk],
            )
            if model == "gemini-2.5-flash":
                raise Exception("429 RESOURCE_EXHAUSTED: quota exceeded")
            return SimpleNamespace(
                text="Grounded answer",
                candidates=[SimpleNamespace(grounding_metadata=metadata)],
            )

    class FakeClient:
        def __init__(self, api_key: str):
            captured["api_key"] = api_key
            self.models = FakeModels()

    monkeypatch.setattr("grounding.genai", SimpleNamespace(Client=FakeClient))
    monkeypatch.setattr("grounding.get_api_key", lambda: "fake-key")

    monkeypatch.setenv(
        "GEMINI_FALLBACK_SEARCH_GROUNDING_MODELS",
        "gemini-2.5-flash-lite",
    )

    answer, used_model, queries, sources, errors = invoke_with_search_grounding(
        history=[("user", "Who is Acme?")],
        prompt="What is new with Acme?",
        system_prompt="Be concise.",
        model_name="gemini-2.5-flash",
        temperature=0.2,
    )

    assert captured["api_key"] == "fake-key"
    assert captured["models"] == ["gemini-2.5-flash", "gemini-2.5-flash-lite"]
    assert "What is new with Acme?" in str(captured["contents"])
    assert answer == "Grounded answer"
    assert used_model == "gemini-2.5-flash-lite"
    assert queries == ["acme latest news"]
    assert sources[0]["uri"] == "https://example.com/acme"
    assert len(errors) == 1
