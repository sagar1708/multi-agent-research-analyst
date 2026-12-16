"""Graph wiring: supervisor in the middle, specialists around it."""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from research_analyst.agents.critic_agent import critic_node
from research_analyst.agents.retrieval import live_paper_source
from research_analyst.agents.retrieval_agent import make_retrieval_node
from research_analyst.agents.synthesis_agent import make_synthesis_node
from research_analyst.core.llm_client import get_llm
from research_analyst.core.state import ResearchState, initial_state
from research_analyst.core.supervisor import decide_next, supervisor_node


def build_graph(llm=None, paper_source=None):
    """Compile the research analyst graph.

    ``llm`` is any object with a ``synthesize`` method (see llm_client).
    ``paper_source`` is a callable ``(question, max_results) -> list[Paper]``;
    the live arXiv/OpenAlex source is used when none is given, which is how
    tests and the eval harness inject fixtures instead of the network.
    """
    llm = llm or get_llm()
    paper_source = paper_source or live_paper_source

    workflow = StateGraph(ResearchState)
    workflow.add_node("supervisor", supervisor_node)
    workflow.add_node("retrieval", make_retrieval_node(paper_source))
    workflow.add_node("synthesis", make_synthesis_node(llm))
    workflow.add_node("critic", critic_node)

    workflow.add_edge(START, "supervisor")
    workflow.add_conditional_edges(
        "supervisor",
        decide_next,
        {
            "retrieval": "retrieval",
            "synthesis": "synthesis",
            "critic": "critic",
            END: END,
        },
    )
    workflow.add_edge("retrieval", "supervisor")
    workflow.add_edge("synthesis", "supervisor")
    workflow.add_edge("critic", "supervisor")
    return workflow.compile()


def run_research(question: str, llm=None, paper_source=None) -> ResearchState:
    """Run one question end to end and return the final state."""
    app = build_graph(llm=llm, paper_source=paper_source)
    return app.invoke(initial_state(question))
