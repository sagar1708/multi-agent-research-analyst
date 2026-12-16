"""Critic grounding checks, including the fabricated-citation case."""

from research_analyst.agents.critic_agent import check_grounding, critic_node
from research_analyst.agents.retrieval import Passage
from research_analyst.core.state import initial_state

PASSAGES = [
    Passage(id="P1", paper_id="a", paper_title="One", text="First passage."),
    Passage(id="P2", paper_id="b", paper_title="Two", text="Second passage."),
]


def test_grounded_answer_passes():
    grounded, fabricated = check_grounding(
        "- A real claim from the evidence. [P1]\n- Another one. [P2]",
        PASSAGES,
    )
    assert grounded is True
    assert fabricated == []


def test_fabricated_citation_is_caught():
    grounded, fabricated = check_grounding(
        "- A claim citing a paper that was never retrieved. [P9]",
        PASSAGES,
    )
    assert grounded is False
    assert fabricated == ["P9"]


def test_mixed_real_and_fabricated_citations_fail():
    grounded, fabricated = check_grounding(
        "- Real. [P1]\n- Made up. [P7]",
        PASSAGES,
    )
    assert grounded is False
    assert fabricated == ["P7"]


def test_answer_without_citations_fails():
    grounded, fabricated = check_grounding("An answer with no citations.", PASSAGES)
    assert grounded is False
    assert fabricated == []


def test_critic_node_reports_feedback_for_bad_citation():
    state = initial_state("Any question?")
    state["passages"] = PASSAGES
    state["answer"] = "- Invented support. [P42]"
    update = critic_node(state)
    assert update["grounded"] is False
    assert "P42" in update["feedback"]
