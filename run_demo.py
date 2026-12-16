"""CLI demo: ask one research question and print the cited answer.

Examples (run from the project root):

    # Fully offline - stub LLM with the built-in eval fixtures:
    python run_demo.py --provider stub --use-eval-fixtures

    # Live retrieval from arXiv and OpenAlex, stub LLM (no API key):
    python run_demo.py --provider stub \
        --question "What does the research evidence say about meditation?"

    # Live retrieval with a real Claude model (needs ANTHROPIC_API_KEY):
    python run_demo.py --provider anthropic \
        --question "How does spaced repetition compare with rereading?"
"""

from __future__ import annotations

import argparse
import sys

from research_analyst.core.graph import run_research
from research_analyst.core.llm_client import get_llm
from research_analyst.eval.eval_dataset import DATASET
from research_analyst.eval.harness import fixture_paper_source

DEFAULT_QUESTION = (
    "What does the research evidence say about meditation and anxiety?"
)


def _fixture_source_for(question: str):
    """Find the eval item matching a question, if there is one."""
    for item in DATASET:
        if item["question"].strip().lower() == question.strip().lower():
            return fixture_paper_source(item)
    return fixture_paper_source(DATASET[0])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question", default=DEFAULT_QUESTION)
    parser.add_argument(
        "--provider",
        choices=["stub", "anthropic"],
        default=None,
        help="LLM provider (default: from LLM_PROVIDER env, else stub)",
    )
    parser.add_argument(
        "--use-eval-fixtures",
        action="store_true",
        help="Use the eval dataset fixtures instead of live retrieval",
    )
    args = parser.parse_args()

    llm = get_llm(args.provider)
    paper_source = (
        _fixture_source_for(args.question) if args.use_eval_fixtures else None
    )
    final = run_research(args.question, llm=llm, paper_source=paper_source)

    print(f"Question: {args.question}")
    print(f"Route:    {final['route']}   LLM: {llm.name}")
    print()
    if final["error"]:
        print(f"Error: {final['error']}")
        return 1
    if not final["passages"]:
        print("No papers were retrieved for this question.")
        return 1
    print("Answer:")
    print(final["answer"])
    print()
    print(f"Grounded: {'yes' if final['grounded'] else 'no'}")
    print()
    print("Sources:")
    seen: list[str] = []
    for passage in final["passages"]:
        if passage.paper_title in seen:
            continue
        seen.append(passage.paper_title)
        paper = next(
            (p for p in final["papers"] if p.id == passage.paper_id), None
        )
        year = f" ({paper.year})" if paper and paper.year else ""
        url = f" - {paper.url}" if paper and paper.url else ""
        print(f"  [{passage.id}] {passage.paper_title}{year}{url}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
