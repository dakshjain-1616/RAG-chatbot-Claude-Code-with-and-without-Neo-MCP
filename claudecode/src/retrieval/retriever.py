"""Hybrid retrieval with RRF fusion and optional reranking + query transformations."""
from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.retrieval.bm25 import BM25Index
    from src.retrieval.store import VectorStore

_RRF_K = 60   # standard RRF constant


def _rrf_fuse(lists: list[list[dict]], weights: list[float]) -> list[dict]:
    """Reciprocal Rank Fusion across multiple ranked lists."""
    scores: dict[str, float] = {}
    docs: dict[str, dict] = {}

    for ranked, weight in zip(lists, weights):
        for rank, hit in enumerate(ranked):
            key = f"{hit['source']}::{hit['chunk_index']}"
            scores[key] = scores.get(key, 0.0) + weight / (_RRF_K + rank + 1)
            if key not in docs:
                docs[key] = hit

    merged = []
    for key, score in sorted(scores.items(), key=lambda x: x[1], reverse=True):
        doc = dict(docs[key])
        doc["score"] = score
        merged.append(doc)
    return merged


class HybridRetriever:
    def __init__(
        self,
        vector_store: "VectorStore",
        bm25_index: "BM25Index",
        top_k: int = 6,
        bm25_weight: float = 0.3,
        dense_weight: float = 0.7,
        rerank: bool = False,
        log_path: str | None = None,
    ):
        self.vector_store = vector_store
        self.bm25_index = bm25_index
        self.top_k = top_k
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight
        self.rerank = rerank
        self._log_path = log_path
        self._reranker = None

    def _get_reranker(self):
        if self._reranker is None:
            try:
                from sentence_transformers import CrossEncoder
                self._reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
            except Exception:
                self._reranker = False
        return self._reranker if self._reranker is not False else None

    def retrieve(self, query: str, top_k: int | None = None) -> list[dict]:
        k = top_k or self.top_k
        fetch_k = k * 3

        dense_hits = self.vector_store.query(query, top_k=fetch_k)
        sparse_hits = self.bm25_index.query(query, top_k=fetch_k)

        fused = _rrf_fuse(
            [dense_hits, sparse_hits],
            [self.dense_weight, self.bm25_weight],
        )[:k]

        if self.rerank and fused:
            fused = self._rerank(query, fused)

        self._log(query, fused)
        return fused

    def _rerank(self, query: str, hits: list[dict]) -> list[dict]:
        reranker = self._get_reranker()
        if reranker is None:
            return hits
        pairs = [(query, h["text"]) for h in hits]
        scores = reranker.predict(pairs)
        for hit, score in zip(hits, scores):
            hit["rerank_score"] = float(score)
        return sorted(hits, key=lambda x: x.get("rerank_score", 0), reverse=True)

    def _log(self, query: str, hits: list[dict]) -> None:
        if not self._log_path:
            return
        import time
        Path(self._log_path).parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "ts": time.time(),
            "query": query,
            "hits": [{"source": h["source"], "score": h["score"]} for h in hits],
        }
        with open(self._log_path, "a") as f:
            f.write(json.dumps(entry) + "\n")


def multi_query_retrieve(
    queries: list[str],
    retriever: HybridRetriever,
    top_k: int = 6,
) -> list[dict]:
    """Retrieve for multiple query variants, deduplicate via RRF."""
    all_hits: list[list[dict]] = []
    for q in queries:
        all_hits.append(retriever.retrieve(q, top_k=top_k))
    weights = [1.0] * len(all_hits)
    return _rrf_fuse(all_hits, weights)[:top_k]
