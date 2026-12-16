"""Supervisor: classifies the question and routes between agents.

The supervisor is the hub of the graph. Every specialist returns control to
it, and it decides the next step from the state:

    start -> retrieval -> synthesis -> critic -> finish
                                  ^        |
                                  |________|  revision, at most MAX_REVISIONS

Routing the question itself is a small deterministic classifier. It picks
one of three routes, which also controls how many passages retrieval keeps.
"""

from __future__ import annotations

from langgraph.graph import END

from research_analyst.core.state import (
    MAX_REVISIONS,
    ROUTE_COMPARISON,
    ROUTE_EVIDENCE_REVIEW,
    ROUTE_FACT_LOOKUP,
    ResearchState,
)

# How many ranked passages each route keeps for synthesis.
ROUTE_TOP_N = {
    ROUTE_FACT_LOOKUP: 5,
    ROUTE_COMPARISON: 8,
    ROUTE_EVIDENCE_REVIEW: 8,
}

_COMPARISON_MARKERS = (
    "compare",
    "comparison",
    "versus",
    " vs ",
    "difference between",
    "differ from",
    "better than",
)

_EVIDENCE_MARKERS = (
    "evidence",
    "studies",
    "study",
    "trial",
    "findings",
    "research say",
    "research shows",
    "systematic review",
    "meta-analysis",
    "literature",
)


def classify_route(question: str) -> str:
    """Classify a question into one of the three routes.

    Deliberately simple keyword rules so routing is deterministic and can
    be scored exactly by the eval harness.
    """
    text = f" {question.lower()} "
    if any(marker in text for marker in _COMPARISON_MARKERS):
        return ROUTE_COMPARISON
    if any(marker in text for marker in _EVIDENCE_MARKERS):
        return ROUTE_EVIDENCE_REVIEW
    return ROUTE_FACT_LOOKUP


def supervisor_node(state: ResearchState) -> dict:
    """Assign the route on the first pass; do nothing afterwards."""
    if not state.get("route"):
        return {"route": classify_route(state["question"])}
    return {}


def decide_next(state: ResearchState) -> str:
    """Pick the next node from the current state (used as the router)."""
    if state.get("error"):
        return END
    if not state.get("retrieval_done"):
        return "retrieval"
    if not state.get("passages"):
        return END
    if not state.get("answer"):
        return "synthesis"
    if not state.get("critic_done"):
        return "critic"
    if not state.get("grounded") and state.get("attempts", 0) <= MAX_REVISIONS:
        return "synthesis"
    return END
