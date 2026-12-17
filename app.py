"""Browser chat UI for the School ERP help-desk RAG assistant.

Run:  streamlit run app.py
"""
from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

from rag.pipeline import RagPipeline

DATA = Path(__file__).parent / "data"
EXAMPLES = [
    "How do teachers mark attendance?",
    "My payment was deducted but shows pending, what should I do?",
    "Who can publish exam results?",
    "How do I add a second child to my parent account?",
]

st.set_page_config(page_title="School ERP Help Desk", page_icon="🎓")


@st.cache_resource(show_spinner="Indexing documents...")
def load_pipeline(offline: bool) -> RagPipeline:
    rag = RagPipeline(offline=offline)
    if rag.store.count() == 0:
        rag.ingest(DATA)
    return rag


has_key = bool(os.getenv("GEMINI_API_KEY"))
with st.sidebar:
    st.header("Settings")
    offline = st.toggle("Offline mode (no Gemini)", value=not has_key, disabled=not has_key)
    if not has_key:
        st.caption("GEMINI_API_KEY not set, so offline mode is used.")
    k = st.slider("Passages to retrieve", 1, 8, 4)
    st.divider()
    st.caption("Answers come only from the documents in the `data/` folder.")
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

rag = load_pipeline(offline)
st.title("🎓 School ERP Help Desk")
st.caption(f"RAG assistant · embedder: {rag.embedder.name} · model: {rag.llm.name}")

if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            with st.expander("Sources"):
                for i, s in enumerate(m["sources"], 1):
                    st.markdown(f"**[{i}]** {s}")

question = st.chat_input("Ask a question about attendance, fees, exams, accounts...")
if not st.session_state.messages:
    st.write("Try one of these:")
    cols = st.columns(2)
    for i, ex in enumerate(EXAMPLES):
        if cols[i % 2].button(ex, key=f"ex{i}"):
            question = ex

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching documents..."):
            try:
                ans = rag.ask(question, k)
                text = ans.text
                sources = [f"{h.source} / {h.section} (distance {h.distance:.2f})" for h in ans.sources]
            except Exception as e:  # show API problems in the chat instead of a stack trace
                text, sources = f"Sorry, something went wrong: `{type(e).__name__}`. Check your API key and model name.", []
        st.markdown(text)
        if sources:
            with st.expander("Sources"):
                for i, s in enumerate(sources, 1):
                    st.markdown(f"**[{i}]** {s}")
    st.session_state.messages.append({"role": "assistant", "content": text, "sources": sources})
