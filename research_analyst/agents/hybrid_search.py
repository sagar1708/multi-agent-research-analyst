"""Hybrid ranking: BM25 keyword search plus dense embeddings, fused with
Reciprocal Rank Fusion (RRF).

BM25 is good at exact terms; dense vectors are good at paraphrases. Running
both and fusing the two rankings with RRF is a simple, well-tested way to
get a ranking that is better than either one on its own.

The dense side prefers sentence-transformers with BAAI/bge-small-en-v1.5.
That package (and its model download) is heavy, so when it is unavailable
the code falls back to a small deterministic hashing embedder. The fallback
keeps tests and offline runs working with no downloads at all.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import replace

import numpy as np
from rank_bm25 import BM25Okapi

from research_analyst.agents.retrieval import Passage

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def reciprocal_rank_fusion(
    rankings: list[list[str]], k: int = 60
) -> dict[str, float]:
    """Combine ranked id lists into one score per id.

    Each list contributes ``1 / (k + rank)`` for every id it contains, with
    ranks starting at 1. Ids ranked highly by several lists float to the top.
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return scores


class HashingEmbedder:
    """Deterministic bag-of-words hashing embedder (offline fallback).

    Each token is hashed into a fixed-size vector with a signed increment.
    No training and no downloads; the same text always gives the same vector.
    """

    def __init__(self, dim: int = 256):
        self.dim = dim

    def embed(self, texts: list[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), self.dim), dtype=np.float64)
        for row, text in enumerate(texts):
            for token in tokenize(text):
                digest = hashlib.md5(token.encode("utf-8")).digest()
                index = int.from_bytes(digest[:2], "little") % self.dim
                sign = 1.0 if digest[2] % 2 == 0 else -1.0
                matrix[row, index] += sign
            norm = np.linalg.norm(matrix[row])
            if norm > 0:
                matrix[row] /= norm
        return matrix


class SentenceTransformerEmbedder:
    """Dense embedder backed by sentence-transformers, loaded lazily.

    If the model cannot be loaded (package missing, no network for the
    download), embedding calls quietly delegate to the hashing fallback so
    a run never hard-fails just because the heavy model is absent.
    """

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        self.model_name = model_name
        self._model = None
        self._fallback = HashingEmbedder()

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed(self, texts: list[str]) -> np.ndarray:
        try:
            model = self._load()
            vectors = model.encode(texts, normalize_embeddings=True)
            return np.asarray(vectors, dtype=np.float64)
        except Exception:
            return self._fallback.embed(texts)


def get_embedder(prefer_dense: bool = True):
    """Return the best embedder available in this environment."""
    if prefer_dense:
        try:
            import sentence_transformers  # noqa: F401

            return SentenceTransformerEmbedder()
        except ImportError:
            pass
    return HashingEmbedder()


class HybridSearcher:
    """Ranks a fixed passage set for arbitrary queries."""

    def __init__(self, passages: list[Passage], embedder=None):
        self.passages = list(passages)
        self.embedder = embedder or get_embedder()
        tokenized = [tokenize(p.text) for p in self.passages]
        self._bm25 = BM25Okapi(tokenized) if self.passages else None
        self._vectors = (
            self.embedder.embed([p.text for p in self.passages])
            if self.passages
            else np.zeros((0, 0))
        )

    def _ranking(self, scores: np.ndarray) -> list[str]:
        order = np.argsort(-scores, kind="stable")
        return [self.passages[i].id for i in order]

    def search(self, query: str, top_n: int = 8) -> list[Passage]:
        """Return the top passages for a query, best first, with scores."""
        if not self.passages:
            return []
        bm25_scores = np.asarray(
            self._bm25.get_scores(tokenize(query)), dtype=np.float64
        )
        query_vector = self.embedder.embed([query])[0]
        if self._vectors.shape[1] == query_vector.shape[0]:
            dense_scores = self._vectors @ query_vector
        else:  # pragma: no cover - embedders disagreeing should not happen
            dense_scores = np.zeros(len(self.passages))
        fused = reciprocal_rank_fusion(
            [self._ranking(bm25_scores), self._ranking(dense_scores)]
        )
        ordered_ids = sorted(fused, key=lambda pid: (-fused[pid], pid))
        by_id = {p.id: p for p in self.passages}
        results = []
        for passage_id in ordered_ids[:top_n]:
            results.append(replace(by_id[passage_id], score=fused[passage_id]))
        return results


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two vectors (used in tests)."""
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)
