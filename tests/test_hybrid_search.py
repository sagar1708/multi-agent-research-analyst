"""Hybrid search: RRF fusion math, BM25 ranking, embedder fallback."""

import numpy as np
import pytest
from rank_bm25 import BM25Okapi

from research_analyst.agents.hybrid_search import (
    HashingEmbedder,
    HybridSearcher,
    cosine_similarity,
    reciprocal_rank_fusion,
    tokenize,
)
from research_analyst.agents.retrieval import Passage


def _passage(pid: str, text: str) -> Passage:
    return Passage(id=pid, paper_id=f"paper-{pid}", paper_title=pid, text=text)


def test_rrf_single_list_scores():
    scores = reciprocal_rank_fusion([["a", "b"]], k=60)
    assert scores["a"] == pytest.approx(1 / 61)
    assert scores["b"] == pytest.approx(1 / 62)


def test_rrf_rewards_ids_ranked_by_both_lists():
    scores = reciprocal_rank_fusion([["a", "b"], ["c", "a"]], k=60)
    # "a" is ranked by both lists, so it must beat "c" (one first place)
    # and "b" (one second place).
    assert scores["a"] > scores["c"] > scores["b"]


def test_bm25_ranks_keyword_match_first():
    corpus = [
        tokenize("caffeine improves reaction time in tired adults"),
        tokenize("the history of maritime trade in the atlantic"),
        tokenize("photosynthesis rates in shaded forest plants"),
    ]
    bm25 = BM25Okapi(corpus)
    scores = bm25.get_scores(tokenize("caffeine reaction time"))
    assert int(np.argmax(scores)) == 0


def test_hashing_embedder_is_deterministic_and_normalised():
    embedder = HashingEmbedder(dim=64)
    first = embedder.embed(["caffeine and reaction time"])[0]
    second = embedder.embed(["caffeine and reaction time"])[0]
    assert np.allclose(first, second)
    assert cosine_similarity(first, second) == pytest.approx(1.0)
    other = embedder.embed(["maritime trade history"])[0]
    assert cosine_similarity(first, other) < 1.0


def test_hybrid_search_returns_relevant_passage_first():
    passages = [
        _passage("P1", "Caffeine doses improved reaction time in sleep-deprived adults."),
        _passage("P2", "Maritime trade routes shaped coastal economies for centuries."),
        _passage("P3", "Forest plants adjust photosynthesis rates under shade."),
    ]
    searcher = HybridSearcher(passages, embedder=HashingEmbedder())
    results = searcher.search("How does caffeine affect reaction time?", top_n=3)
    assert results[0].id == "P1"
    assert all(r.score > 0 for r in results)
