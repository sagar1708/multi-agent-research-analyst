"""Streamlit web app for the multi-agent research analyst.

Run from the project root:

    streamlit run app.py

Pick the stub provider to try it with no API key (retrieval is still live),
or the anthropic provider with ANTHROPIC_API_KEY set for real answers.
"""

from __future__ import annotations

import streamlit as st

from research_analyst.core.graph import run_research
from research_analyst.core.llm_client import get_llm

st.set_page_config(page_title="Multi-Agent Research Analyst", layout="centered")
st.title("Multi-Agent Research Analyst")
st.write(
    "Ask a research question. A team of agents retrieves papers from arXiv "
    "and OpenAlex, writes an answer with a citation for every claim, and a "
    "critic agent checks every citation before you see the answer."
)

question = st.text_input(
    "Research question",
    value="What does the research evidence say about meditation and anxiety?",
)
provider = st.selectbox("LLM provider", ["stub", "anthropic"], index=0)

if st.button("Run research"):
    with st.spinner("Retrieving, synthesising, and checking citations..."):
        try:
            llm = get_llm(provider)
            final = run_research(question, llm=llm)
        except Exception as exc:
            st.error(f"Run failed: {exc}")
            st.stop()

    if final["error"]:
        st.error(final["error"])
    elif not final["passages"]:
        st.warning("No papers were retrieved for this question.")
    else:
        st.subheader("Answer")
        st.markdown(final["answer"])
        st.caption(
            f"Route: {final['route']} - "
            f"Grounded: {'yes' if final['grounded'] else 'no'} - "
            f"Attempts: {final['attempts']}"
        )
        st.subheader("Sources")
        seen: set[str] = set()
        for passage in final["passages"]:
            if passage.paper_title in seen:
                continue
            seen.add(passage.paper_title)
            paper = next(
                (p for p in final["papers"] if p.id == passage.paper_id), None
            )
            label = f"[{passage.id}] {passage.paper_title}"
            if paper and paper.url:
                st.markdown(f"- [{label}]({paper.url})")
            else:
                st.markdown(f"- {label}")
