import os
from typing import List, Tuple

from auth import get_api_key
from config import DEFAULT_SEARCH_GROUNDING_MODELS

try:
    from google import genai
    from google.genai import types as google_genai_types
except ModuleNotFoundError:  # pragma: no cover - depends on optional install
    genai = None
    google_genai_types = None


def get_available_search_grounding_models() -> list[str]:
    env_value = os.getenv("GEMINI_SEARCH_GROUNDING_MODELS", "")
    configured = [item.strip() for item in env_value.split(",") if item.strip()]
    models = configured or DEFAULT_SEARCH_GROUNDING_MODELS
    return list(dict.fromkeys(models))


def get_default_search_grounding_model() -> str:
    return os.getenv("GEMINI_SEARCH_GROUNDING_MODEL", DEFAULT_SEARCH_GROUNDING_MODELS[0])


def parse_grounding_model_chain(
    primary_model: str, fallback_models: list[str] | None = None
) -> list[str]:
    configured = fallback_models or []
    if not configured:
        env_value = os.getenv("GEMINI_FALLBACK_SEARCH_GROUNDING_MODELS", "")
        configured = [item.strip() for item in env_value.split(",") if item.strip()]

    chain: list[str] = []
    for candidate in [primary_model, *configured, *get_available_search_grounding_models()]:
        if candidate and candidate not in chain:
            chain.append(candidate)
    return chain


def is_grounding_limit_error(exc: Exception) -> bool:
    message = str(exc).lower()
    signals = [
        "429",
        "quota",
        "rate limit",
        "resource exhausted",
        "resource_exhausted",
        "too many requests",
        "exceeded",
        "limit reached",
        "invalid_argument",
        "unexpected model name format",
        "model not found",
        "unsupported model",
    ]
    return any(signal in message for signal in signals)


def extract_grounding_metadata(response) -> tuple[list[str], list[dict[str, str]]]:
    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        return [], []

    metadata = getattr(candidates[0], "grounding_metadata", None)
    if metadata is None:
        return [], []

    queries = list(getattr(metadata, "web_search_queries", None) or [])
    sources: list[dict[str, str]] = []
    seen_uris: set[str] = set()
    for chunk in getattr(metadata, "grounding_chunks", None) or []:
        web = getattr(chunk, "web", None)
        if web is None:
            continue
        uri = getattr(web, "uri", "") or ""
        if not uri or uri in seen_uris:
            continue
        seen_uris.add(uri)
        sources.append(
            {
                "title": getattr(web, "title", "") or "Untitled",
                "uri": uri,
                "domain": getattr(web, "domain", "") or "",
            }
        )
    return queries, sources


def build_grounded_prompt(history: List[Tuple[str, str]], prompt: str) -> str:
    history_lines: list[str] = []
    for role, text in history:
        prefix = "User" if role == "user" else "Assistant"
        history_lines.append(f"{prefix}: {text}")
    history_block = "\n".join(history_lines) if history_lines else "No prior chat history."
    return (
        "Use Google Search grounding to supplement the answer with fresh public web information when needed.\n"
        "Cite factual web claims conservatively and avoid overstating uncertain search results.\n\n"
        f"Conversation history:\n{history_block}\n\n"
        f"User question:\n{prompt}"
    )


def invoke_with_search_grounding(
    *,
    history: List[Tuple[str, str]],
    prompt: str,
    system_prompt: str,
    model_name: str,
    temperature: float,
) -> tuple[str, str, list[str], list[dict[str, str]], list[str]]:
    if genai is None or google_genai_types is None:
        raise ModuleNotFoundError("google-genai is required for Gemini Search grounding.")

    chain = parse_grounding_model_chain(model_name)
    if not chain:
        raise ValueError("Grounding model chain is empty.")

    errors: list[str] = []
    last_exc: Exception | None = None
    client = genai.Client(api_key=get_api_key())
    contents = build_grounded_prompt(history=history, prompt=prompt)

    for index, candidate_model in enumerate(chain):
        try:
            response = client.models.generate_content(
                model=candidate_model,
                contents=contents,
                config=google_genai_types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=temperature,
                    tools=[google_genai_types.Tool(google_search=google_genai_types.GoogleSearch())],
                ),
            )
            queries, sources = extract_grounding_metadata(response)
            answer = getattr(response, "text", None) or str(response)
            return answer, candidate_model, queries, sources, errors
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if index == len(chain) - 1 or not is_grounding_limit_error(exc):
                raise
            errors.append(f"{candidate_model}: {exc}")

    if last_exc is not None:
        raise last_exc
    raise RuntimeError("Grounded request failed without an exception.")
