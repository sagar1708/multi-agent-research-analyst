"""End-to-end graph runs, offline, with fixture papers."""

from research_analyst.core.graph import run_research
from research_analyst.core.llm_client import StubLLM
from research_analyst.eval.eval_dataset import DATASET
from research_analyst.eval.harness import fixture_paper_source


def test_full_run_with_stub_llm_is_grounded():
    item = DATASET[0]
    final = run_research(
        item["question"], llm=StubLLM(), paper_source=fixture_paper_source(item)
    )
    assert final["route"] == item["expected_route"]
    assert final["grounded"] is True
    assert final["answer"]
    assert final["citations"]
    assert all(fact.lower() in final["answer"].lower() for fact in item["key_facts"])


class FabricateOnceLLM:
    """First draft cites a made-up passage; later drafts behave."""

    name = "fabricate-once"

    def __init__(self):
        self.calls = 0

    def synthesize(self, question, passages, feedback=""):
        self.calls += 1
        if self.calls == 1:
            return "- A claim backed by a source that does not exist. [P99]"
        return f"- A claim from the real evidence. [{passages[0].id}]"


def test_critic_rejection_triggers_one_revision():
    item = DATASET[0]
    llm = FabricateOnceLLM()
    final = run_research(
        item["question"], llm=llm, paper_source=fixture_paper_source(item)
    )
    assert llm.calls == 2
    assert final["attempts"] == 2
    assert final["grounded"] is True
