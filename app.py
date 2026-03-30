import streamlit as st

from chat_state import init_state, to_langchain_messages
from config import SYSTEM_PROMPT
from grounding import (
    build_grounded_prompt,
    extract_grounding_metadata,
    get_available_search_grounding_models,
    get_default_search_grounding_model,
    parse_grounding_model_chain,
    is_grounding_limit_error,
    invoke_with_search_grounding,
)
from llm import (
    build_llm,
    get_available_models,
    invoke_with_model_fallback,
    is_model_limit_error,
    normalize_model_name,
    parse_model_chain,
)
from ui import render_history, render_model_panel, sidebar


def main() -> None:
    st.set_page_config(page_title="Gemini Chatbot", page_icon=":speech_balloon:", layout="centered")
    init_state()

    st.title("Gemini Chatbot")
    st.caption("Streamlit + LangChain + Gemini Developer API")

    (
        model_name,
        fallback_models,
        enable_search_grounding,
        grounding_model,
        grounding_fallback_models,
        temperature,
    ) = sidebar()
    render_history()
    render_model_panel()

    prompt = st.chat_input("Ask something...")
    if not prompt:
        return

    st.session_state.chat_history.append(("user", prompt))
    with st.chat_message("user"):
        st.markdown(prompt)

    try:
        if enable_search_grounding:
            answer, used_grounding_model, queries, sources, grounding_errors = invoke_with_search_grounding(
                history=st.session_state.chat_history[:-1],
                prompt=prompt,
                system_prompt=st.session_state.system_prompt,
                model_name=grounding_model,
                temperature=temperature,
            )
            st.session_state.last_model = ""
            st.session_state.model_failovers = []
            st.session_state.last_grounding_model = used_grounding_model
            st.session_state.grounding_queries = queries
            st.session_state.grounding_sources = sources
            st.session_state.grounding_failovers = grounding_errors
        else:
            messages = to_langchain_messages(
                history=st.session_state.chat_history,
                system_prompt=st.session_state.system_prompt,
            )
            response, used_model, failovers = invoke_with_model_fallback(
                messages=messages,
                model_chain=parse_model_chain(model_name, fallback_models),
                temperature=temperature,
            )
            st.session_state.last_model = used_model
            st.session_state.model_failovers = failovers
            st.session_state.last_grounding_model = ""
            st.session_state.grounding_queries = []
            st.session_state.grounding_sources = []
            st.session_state.grounding_failovers = []
            answer = response.content if isinstance(response.content, str) else str(response.content)
    except Exception as exc:
        st.session_state.last_model = ""
        st.session_state.model_failovers = []
        st.session_state.last_grounding_model = ""
        st.session_state.grounding_queries = []
        st.session_state.grounding_sources = []
        st.session_state.grounding_failovers = []
        answer = f"Request failed: {exc}"

    st.session_state.chat_history.append(("assistant", answer))
    with st.chat_message("assistant"):
        st.markdown(answer)


if __name__ == "__main__":
    main()
