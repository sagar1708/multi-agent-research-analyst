"""Critic agent: verify that every citation in the answer is real.

The check is deliberately rule-based, not another LLM call. A citation is
grounded only if its passage id was actually retrieved for this question.
An answer with no citations at all also fails - an uncited claim is just as
unverifiable as a made-up one. When the check fails, the critic records
feedback naming the bad ids and the supervisor sends the answer back to
synthesis for revision.
"""

from __future__ import annotations

from research_analyst.agents.synthesis_agent import extract_citations
from research_analyst.core.state import ResearchState


def check_grounding(answer: str, passages) -> tuple[bool, list[str]]:
    """Return (grounded, list of citation ids that were not retrieved)."""
    retrieved_ids = {p.id for p in passages}
    cited = extract_citations(answer)
    fabricated = [cid for cid in cited if cid not in retrieved_ids]
    grounded = bool(cited) and not fabricated
    return grounded, fabricated


def critic_node(state: ResearchState) -> dict:
    grounded, fabricated = check_grounding(state["answer"], state["passages"])
    if grounded:
        return {"critic_done": True, "grounded": True, "feedback": ""}
    if fabricated:
        feedback = (
            "These citation ids were not in the retrieved evidence and must "
            f"be removed or replaced: {', '.join(fabricated)}. Only cite "
            "passage ids from the evidence list."
        )
    else:
        feedback = (
            "The draft contains no citations. Add a citation id from the "
            "evidence list to every bullet."
        )
    return {"critic_done": True, "grounded": False, "feedback": feedback}
