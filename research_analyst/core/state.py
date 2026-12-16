"""Shared state for the research analyst graph.

Every agent reads from and writes to one typed state object. The supervisor
passes control between the specialist agents, and each specialist fills in
more of the state until the answer is grounded and the run can finish.
"""

from __future__ import annotations

from typing import TypedDict

from research_analyst.agents.retrieval import Paper, Passage

# Route names the supervisor can assign to a question.
ROUTE_FACT_LOOKUP = "fact_lookup"
ROUTE_COMPARISON = "comparison"
ROUTE_EVIDENCE_REVIEW = "evidence_review"

# How many times the critic may send an answer back for revision.
MAX_REVISIONS = 2


class ResearchState(TypedDict):
    """The single state object shared by all agents in the graph."""

    question: str
    route: str
    papers: list[Paper]
    passages: list[Passage]
    retrieval_done: bool
    answer: str
    citations: list[str]
    attempts: int
    critic_done: bool
    grounded: bool
    feedback: str
    error: str


def initial_state(question: str) -> ResearchState:
    """Build a fresh state for one question."""
    return ResearchState(
        question=question,
        route="",
        papers=[],
        passages=[],
        retrieval_done=False,
        answer="",
        citations=[],
        attempts=0,
        critic_done=False,
        grounded=False,
        feedback="",
        error="",
    )
