"""Synthesis agent: write the cited answer from the ranked passages.

Citation ids are written in the answer text like ``[P3]``. They are parsed
back out here and stored on the state so the critic can check them.
"""

from __future__ import annotations

import re

from research_analyst.core.state import ResearchState

_CITATION_RE = re.compile(r"\[(P\d+)\]")


def extract_citations(answer: str) -> list[str]:
    """Pull the distinct citation ids out of an answer, in order seen."""
    seen: list[str] = []
    for match in _CITATION_RE.findall(answer or ""):
        if match not in seen:
            seen.append(match)
    return seen


def make_synthesis_node(llm):
    """Create the synthesis graph node bound to one LLM client."""

    def synthesis_node(state: ResearchState) -> dict:
        feedback = state.get("feedback", "") if state.get("attempts", 0) else ""
        answer = llm.synthesize(state["question"], state["passages"], feedback)
        return {
            "answer": answer,
            "citations": extract_citations(answer),
            "attempts": state.get("attempts", 0) + 1,
            "critic_done": False,
            "grounded": False,
        }

    return synthesis_node
