"""LLM access for the synthesis step.

Two providers are supported:

- ``anthropic``: a real Claude model through langchain-anthropic. Needs
  ``ANTHROPIC_API_KEY`` in the environment. ``MODEL_ID`` picks the model.
- ``stub``: a deterministic stand-in that builds a grounded answer straight
  from the retrieved passages. It needs no API key and no network, so tests,
  the CLI demo, and the eval harness can all run fully offline.

Set ``LLM_PROVIDER=anthropic`` or ``LLM_PROVIDER=stub`` to choose. When the
variable is not set, the anthropic provider is used if an API key is present
and the stub is used otherwise.
"""

from __future__ import annotations

import os
import re

DEFAULT_MODEL_ID = "claude-sonnet-4-5"


def _first_sentences(text: str, count: int = 2) -> str:
    """Return the first ``count`` sentences of a passage, joined cleanly."""
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    picked = [p.strip() for p in parts if p.strip()][:count]
    return " ".join(picked)


class StubLLM:
    """Deterministic LLM stand-in used for offline runs and tests.

    The synthesis it produces is assembled from the top retrieved passages:
    one bullet per passage, quoting its opening sentences and citing the
    passage id. Because it only ever cites passages it was given, its
    answers always pass the critic's grounding check.
    """

    name = "stub"

    def synthesize(self, question: str, passages, feedback: str = "") -> str:
        if not passages:
            return "No evidence was retrieved for this question."
        bullets = []
        for passage in passages[:4]:
            text = _first_sentences(passage.text, count=2)
            bullets.append(f"- {text} [{passage.id}]")
        return "\n".join(bullets)


class AnthropicLLM:
    """Claude-backed synthesis through langchain-anthropic."""

    name = "anthropic"

    def __init__(self, model_id: str | None = None):
        try:
            from langchain_anthropic import ChatAnthropic
        except ImportError as exc:  # pragma: no cover - depends on install
            raise RuntimeError(
                "langchain-anthropic is not installed; install requirements "
                "or set LLM_PROVIDER=stub"
            ) from exc
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set; add it to the environment "
                "or set LLM_PROVIDER=stub"
            )
        self._model_id = model_id or os.environ.get("MODEL_ID", DEFAULT_MODEL_ID)
        self._chat = ChatAnthropic(model=self._model_id, temperature=0)

    def synthesize(self, question: str, passages, feedback: str = "") -> str:
        from langchain_core.messages import HumanMessage

        evidence = "\n\n".join(
            f"[{p.id}] {p.paper_title}\n{p.text}" for p in passages
        )
        prompt = (
            "You are the synthesis agent in a research analyst system.\n"
            "Answer the question using ONLY the evidence passages below.\n"
            "Write a short bulleted answer. Every bullet must end with the "
            "citation id of the passage it came from, written like [P1]. "
            "Never invent a citation id; only use ids that appear below.\n\n"
            f"Question: {question}\n\nEvidence:\n{evidence}"
        )
        if feedback:
            prompt += (
                "\n\nA reviewer rejected the previous draft. Fix it: "
                f"{feedback}"
            )
        result = self._chat.invoke([HumanMessage(content=prompt)])
        return str(result.content).strip()


def get_llm(provider: str | None = None):
    """Create the LLM client selected by argument or environment."""
    choice = (provider or os.environ.get("LLM_PROVIDER") or "").strip().lower()
    if not choice:
        choice = "anthropic" if os.environ.get("ANTHROPIC_API_KEY") else "stub"
    if choice == "stub":
        return StubLLM()
    if choice == "anthropic":
        return AnthropicLLM()
    raise ValueError(f"Unknown LLM_PROVIDER: {choice!r} (use 'anthropic' or 'stub')")
