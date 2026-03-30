from typing import List, Tuple

import streamlit as st
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from config import SYSTEM_PROMPT


def init_state() -> None:
    if "chat_history" not in st.session_state:
        st.session_state.chat_history: List[Tuple[str, str]] = []
    if "system_prompt" not in st.session_state:
        st.session_state.system_prompt = SYSTEM_PROMPT
    if "last_model" not in st.session_state:
        st.session_state.last_model = ""
    if "model_failovers" not in st.session_state:
        st.session_state.model_failovers = []
    if "last_grounding_model" not in st.session_state:
        st.session_state.last_grounding_model = ""
    if "grounding_queries" not in st.session_state:
        st.session_state.grounding_queries = []
    if "grounding_sources" not in st.session_state:
        st.session_state.grounding_sources = []
    if "grounding_failovers" not in st.session_state:
        st.session_state.grounding_failovers = []


def to_langchain_messages(history: List[Tuple[str, str]], system_prompt: str) -> List[BaseMessage]:
    messages: List[BaseMessage] = [SystemMessage(content=system_prompt)]
    for role, text in history:
        if role == "user":
            messages.append(HumanMessage(content=text))
        else:
            messages.append(AIMessage(content=text))
    return messages
