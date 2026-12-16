"""Smoke test: the offline eval harness scores a clean run."""

from research_analyst.eval.eval_dataset import DATASET
from research_analyst.eval.harness import run_evaluation


def test_dataset_shape():
    assert len(DATASET) >= 10
    for item in DATASET:
        assert item["expected_route"] in {
            "fact_lookup",
            "comparison",
            "evidence_review",
        }
        assert len(item["key_facts"]) >= 1
        assert len(item["fixture_papers"]) >= 2


def test_eval_harness_scores():
    report = run_evaluation()
    summary = report["summary"]
    assert summary["items"] == len(DATASET)
    assert summary["routing_accuracy"] == 1.0
    assert summary["citation_grounding"] == 1.0
    assert summary["key_fact_recall"] >= 0.9
    assert summary["avg_latency_s"] > 0
