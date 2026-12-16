"""Deterministic evaluation harness.

Runs every dataset question through the full graph with the stub LLM and
the item's fixture papers, then scores four things:

- routing accuracy: did the supervisor pick the expected route?
- citation grounding: what fraction of cited passages were really
  retrieved (and did the critic end up satisfied)?
- key-fact presence: what fraction of the expected key facts appear in
  the final answer?
- latency: wall-clock seconds per question.

Everything runs offline and deterministically, so scores are reproducible.
Run it with ``python -m research_analyst.eval.harness`` or ``run_eval.py``.
"""

from __future__ import annotations

import time

from research_analyst.agents.critic_agent import check_grounding
from research_analyst.agents.retrieval import Paper
from research_analyst.core.graph import run_research
from research_analyst.core.llm_client import StubLLM
from research_analyst.eval.eval_dataset import DATASET


def fixture_paper_source(item: dict):
    """Build a paper source that returns one dataset item's fixtures."""
    papers = [
        Paper(
            id=f"fixture:{index}",
            title=raw["title"],
            authors=list(raw.get("authors", [])),
            year=raw.get("year"),
            abstract=raw["abstract"],
            source=raw.get("source", "openalex"),
            url=raw.get("url", ""),
        )
        for index, raw in enumerate(item["fixture_papers"])
    ]

    def source(question: str, max_results: int = 10) -> list[Paper]:
        return list(papers)

    return source


def evaluate_item(item: dict, llm=None) -> dict:
    """Run one dataset item and return its raw scores."""
    llm = llm or StubLLM()
    start = time.perf_counter()
    final = run_research(
        item["question"], llm=llm, paper_source=fixture_paper_source(item)
    )
    latency = time.perf_counter() - start

    answer = final["answer"]
    grounded, fabricated = check_grounding(answer, final["passages"])
    cited = final["citations"]
    valid_citations = len(cited) - len(fabricated)
    grounding_rate = valid_citations / len(cited) if cited else 0.0

    answer_lower = answer.lower()
    facts_found = sum(
        1 for fact in item["key_facts"] if fact.lower() in answer_lower
    )
    return {
        "question": item["question"],
        "expected_route": item["expected_route"],
        "actual_route": final["route"],
        "route_ok": final["route"] == item["expected_route"],
        "grounding_rate": grounding_rate,
        "critic_grounded": bool(final["grounded"] and grounded),
        "facts_found": facts_found,
        "facts_total": len(item["key_facts"]),
        "latency_s": latency,
        "answer": answer,
    }


def run_evaluation(dataset: list[dict] | None = None) -> dict:
    """Run the whole dataset and return per-item results plus a summary."""
    dataset = dataset if dataset is not None else DATASET
    llm = StubLLM()
    results = [evaluate_item(item, llm=llm) for item in dataset]
    total = len(results)
    summary = {
        "items": total,
        "routing_accuracy": sum(r["route_ok"] for r in results) / total,
        "citation_grounding": sum(r["grounding_rate"] for r in results) / total,
        "key_fact_recall": sum(r["facts_found"] for r in results)
        / sum(r["facts_total"] for r in results),
        "avg_latency_s": sum(r["latency_s"] for r in results) / total,
    }
    return {"results": results, "summary": summary}


def format_report(report: dict) -> str:
    """Render an evaluation report as a small plain-text table."""
    lines = [
        f"{'#':>2}  {'route':<4}  {'ground':>6}  {'facts':>5}  {'ms':>7}  question",
        "-" * 78,
    ]
    for index, r in enumerate(report["results"], start=1):
        route_mark = "ok" if r["route_ok"] else "MISS"
        lines.append(
            f"{index:>2}  {route_mark:<4}  {r['grounding_rate']:>6.2f}  "
            f"{r['facts_found']}/{r['facts_total']:<3}  "
            f"{r['latency_s'] * 1000:>7.1f}  {r['question'][:44]}"
        )
    s = report["summary"]
    lines += [
        "-" * 78,
        f"items:              {s['items']}",
        f"routing accuracy:   {s['routing_accuracy']:.1%}",
        f"citation grounding: {s['citation_grounding']:.1%}",
        f"key-fact recall:    {s['key_fact_recall']:.1%}",
        f"avg latency:        {s['avg_latency_s'] * 1000:.1f} ms per question",
    ]
    return "\n".join(lines)


def main() -> None:
    print(format_report(run_evaluation()))


if __name__ == "__main__":
    main()
