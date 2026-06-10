"""BM25 sparse retrieval index with persistence."""
from __future__ import annotations

import pickle
import re
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.ingestion.chunker import Chunk


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9]+", text.lower())


class BM25Index:
    def __init__(self):
        self._corpus: list[dict] = []
        self._bm25 = None

    def add_chunks(self, chunks: list["Chunk"]) -> None:
        existing_ids = {c["chunk_id"] for c in self._corpus}
        new = [c for c in chunks if c.chunk_id not in existing_ids]
        if not new:
            return
        self._corpus.extend(
            {
                "chunk_id": c.chunk_id,
                "text": c.text,
                "source": c.source,
                "chunk_index": c.chunk_index,
                "metadata": c.metadata,
                "tokens": _tokenize(c.text),
            }
            for c in new
        )
        self._rebuild()

    def _rebuild(self) -> None:
        from rank_bm25 import BM25Okapi

        if self._corpus:
            self._bm25 = BM25Okapi([c["tokens"] for c in self._corpus])

    def query(self, query_text: str, top_k: int = 10) -> list[dict]:
        if not self._bm25 or not self._corpus:
            return []
        tokens = _tokenize(query_text)
        scores = self._bm25.get_scores(tokens)
        indexed = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:top_k]
        hits = []
        for idx, score in indexed:
            if score <= 0:
                continue
            c = self._corpus[idx]
            hits.append({
                "text": c["text"],
                "source": c["source"],
                "chunk_index": c["chunk_index"],
                "metadata": c["metadata"],
                "score": float(score),
                "retrieval_type": "sparse",
            })
        return hits

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"corpus": self._corpus}, f)

    @classmethod
    def load(cls, path: str) -> "BM25Index":
        idx = cls()
        if Path(path).exists():
            with open(path, "rb") as f:
                data = pickle.load(f)
            idx._corpus = data.get("corpus", [])
            idx._rebuild()
        return idx

    def __len__(self) -> int:
        return len(self._corpus)
