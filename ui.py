import os

import streamlit as st

from auth import get_api_key_status, mask_secret
from config import env_flag
from grounding import (
    get_available_search_grounding_models,
    get_default_search_grounding_model,
    parse_grounding_model_chain,
)
from llm import get_available_models, parse_model_chain


def sidebar() -> tuple[str, list[str], bool, str, list[str], float]:
    st.sidebar.title("Settings")
    available_models = get_available_models()
    configured_primary = os.getenv("GEMINI_MODEL", available_models[0])
    if configured_primary not in available_models:
        available_models = [configured_primary, *available_models]
    model_name = st.sidebar.selectbox(
        "Gemini model",
        options=available_models,
        index=available_models.index(configured_primary),
        help="Model availability and quotas vary by project and region.",
    )
    default_fallbacks = [
        model for model in parse_model_chain(model_name)[1:] if model in available_models
    ]
    fallback_models = st.sidebar.multiselect(
        "Fallback models",
        options=[model for model in available_models if model != model_name],
        default=default_fallbacks,
        help="These models are tried automatically if the primary model hits a quota or rate limit.",
    )
    enable_search_grounding = st.sidebar.checkbox(
        "Enable Google Search grounding",
        value=env_flag("GEMINI_ENABLE_SEARCH_GROUNDING", default=False),
        help="Uses Gemini Search grounding to augment the answer with current public web results.",
    )
    grounding_model_options = get_available_search_grounding_models()
    default_grounding_model = get_default_search_grounding_model()
    if default_grounding_model not in grounding_model_options:
        grounding_model_options = [default_grounding_model, *grounding_model_options]
    grounding_model = st.sidebar.selectbox(
        "Grounding model",
        options=grounding_model_options,
        index=grounding_model_options.index(default_grounding_model),
        disabled=not enable_search_grounding,
        help="Google Search grounding is configured here for Gemini 2.5 Flash models.",
    )
    default_grounding_fallbacks = [
        model for model in parse_grounding_model_chain(grounding_model)[1:] if model in grounding_model_options
    ]
    grounding_fallback_models = st.sidebar.multiselect(
        "Grounding fallback models",
        options=[model for model in grounding_model_options if model != grounding_model],
        default=default_grounding_fallbacks,
        disabled=not enable_search_grounding,
        help="These grounding models are tried automatically if the selected grounding model is rate limited or unavailable.",
    )
    temperature = st.sidebar.slider("Temperature", min_value=0.0, max_value=1.0, value=0.3, step=0.1)
    st.session_state.system_prompt = st.sidebar.text_area(
        "System prompt",
        value=st.session_state.system_prompt,
        height=120,
    )
    if st.sidebar.button("Clear chat"):
        st.session_state.chat_history = []
        st.rerun()

    source, key = get_api_key_status()
    st.sidebar.divider()
    st.sidebar.subheader("Diagnostics")
    st.sidebar.write(f"Key source: `{source}`")
    st.sidebar.write(f"Key detected: `{mask_secret(key)}`")
    st.sidebar.write(f"Model chain: `{', '.join(parse_model_chain(model_name, fallback_models))}`")
    st.sidebar.write(f"Search grounding: `{'on' if enable_search_grounding else 'off'}`")
    if enable_search_grounding:
        st.sidebar.write(
            f"Grounding model chain: `{', '.join(parse_grounding_model_chain(grounding_model, grounding_fallback_models))}`"
        )
    st.sidebar.caption("Masked for safety. If this says 'not set', the app is not seeing your key.")
    return (
        model_name,
        fallback_models,
        enable_search_grounding,
        grounding_model,
        grounding_fallback_models,
        temperature,
    )


def render_history() -> None:
    for role, text in st.session_state.chat_history:
        with st.chat_message("user" if role == "user" else "assistant"):
            st.markdown(text)


def render_model_panel() -> None:
    with st.expander("Last model run", expanded=False):
        if not st.session_state.last_model and not st.session_state.last_grounding_model:
            st.caption("No model invocation yet.")
            return
        if st.session_state.last_model:
            st.write(f"Model used: `{st.session_state.last_model}`")
        if st.session_state.model_failovers:
            st.write("Automatic fallback attempts:")
            for item in st.session_state.model_failovers:
                st.code(item)
        if st.session_state.last_grounding_model:
            st.write(f"Search grounding model used: `{st.session_state.last_grounding_model}`")
        if st.session_state.grounding_failovers:
            st.write("Grounding fallback attempts:")
            for item in st.session_state.grounding_failovers:
                st.code(item)
        if st.session_state.grounding_queries:
            st.write("Grounding queries:")
            for query in st.session_state.grounding_queries:
                st.code(query)
        if st.session_state.grounding_sources:
            st.write("Grounding sources:")
            for source in st.session_state.grounding_sources:
                label = source["title"]
                if source["domain"]:
                    label = f"{label} ({source['domain']})"
                st.markdown(f"- [{label}]({source['uri']})")
