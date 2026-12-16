"""Retrieval agent: fetch papers for the question and rank their passages.

The paper source is injected when the graph is built, so production uses the
live arXiv/OpenAlex fetchers while tests and the eval harness pass fixtures.
"""

from __future__ import annotations

from research_analyst.agents.hybrid_search import HybridSearcher
from research_analyst.agents.retrieval import chunk_papers, dedupe_papers
from research_analyst.core.state import ResearchState
from research_analyst.core.supervisor import ROUTE_TOP_N

MAX_FETCH_RESULTS = 12


def make_retrieval_node(paper_source):
    """Create the retrieval graph node bound to one paper source."""

    def retrieval_node(state: ResearchState) -> dict:
        try:
            papers = paper_source(state["question"], MAX_FETCH_RESULTS)
        except Exception as exc:
            return {
                "retrieval_done": True,
                "papers": [],
                "passages": [],
                "error": f"Retrieval failed: {exc}",
            }
        papers = dedupe_papers(papers)
        passages = chunk_papers(papers)
        searcher = HybridSearcher(passages)
        top_n = ROUTE_TOP_N.get(state.get("route", ""), 5)
        ranked = searcher.search(state["question"], top_n=top_n)
        return {"retrieval_done": True, "papers": papers, "passages": ranked}

    return retrieval_node
