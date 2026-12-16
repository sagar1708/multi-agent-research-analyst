"""Supervisor routing: question classification and next-step decisions."""

from langgraph.graph import END

from research_analyst.core.state import initial_state
from research_analyst.core.supervisor import classify_route, decide_next


def test_classify_fact_lookup():
    assert classify_route("What is the capital of Norway?") == "fact_lookup"
    assert classify_route("How much protein do athletes need?") == "fact_lookup"


def test_classify_comparison():
    assert (
        classify_route("How does tea compare with coffee for alertness?")
        == "comparison"
    )
    assert (
        classify_route("What is the difference between a virus and a bacterium?")
        == "comparison"
    )


def test_classify_evidence_review():
    assert (
        classify_route("What does the research evidence say about yoga?")
        == "evidence_review"
    )
    assert (
        classify_route("What do clinical trials show about this drug?")
        == "evidence_review"
    )


def _state(**overrides):
    state = initial_state("A question?")
    state.update(overrides)
    return state


def test_decide_next_full_flow():
    # Nothing done yet -> retrieval.
    assert decide_next(_state()) == "retrieval"
    # Retrieved but no answer yet -> synthesis.
    assert (
        decide_next(_state(retrieval_done=True, passages=[object()]))
        == "synthesis"
    )
    # Answer written but not checked -> critic.
    assert (
        decide_next(
            _state(retrieval_done=True, passages=[object()], answer="- x [P1]")
        )
        == "critic"
    )


def test_decide_next_revision_loop_is_capped():
    base = dict(
        retrieval_done=True,
        passages=[object()],
        answer="- x [P9]",
        critic_done=True,
        grounded=False,
    )
    # First and second failures go back for revision.
    assert decide_next(_state(attempts=1, **base)) == "synthesis"
    assert decide_next(_state(attempts=2, **base)) == "synthesis"
    # After two revisions the run ends even if still ungrounded.
    assert decide_next(_state(attempts=3, **base)) == END


def test_decide_next_ends_when_grounded_or_stuck():
    grounded = _state(
        retrieval_done=True,
        passages=[object()],
        answer="- x [P1]",
        critic_done=True,
        grounded=True,
        attempts=1,
    )
    assert decide_next(grounded) == END
    no_passages = _state(retrieval_done=True, passages=[])
    assert decide_next(no_passages) == END
    errored = _state(error="boom")
    assert decide_next(errored) == END
