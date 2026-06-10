"""ChromaDB vector store wrapper."""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.ingestion.chunker import Chunk
    from src.retrieval.embedder import Embedder


class VectorStore:
    def __init__(self, collection_name: str, persist_path: str, embedder: "Embedder"):
        import chromadb

        self._embedder = embedder
        self._client = chromadb.PersistentClient(path=persist_path)
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(self, chunks: list["Chunk"]) -> None:
        if not chunks:
            return

        # Filter out already-stored chunks
        existing_ids = set(self._collection.get(ids=[c.chunk_id for c in chunks])["ids"])
        new_chunks = [c for c in chunks if c.chunk_id not in existing_ids]
        if not new_chunks:
            return

        texts = [c.text for c in new_chunks]
        embeddings = self._embedder.embed_batch(texts)
        self._collection.add(
            ids=[c.chunk_id for c in new_chunks],
            embeddings=embeddings,
            documents=texts,
            metadatas=[
                {
                    "source": c.source,
                    "chunk_index": c.chunk_index,
                    **{k: str(v) for k, v in c.metadata.items()},
                }
                for c in new_chunks
            ],
        )

    def query(self, query_text: str, top_k: int = 10) -> list[dict]:
        embedding = self._embedder.embed(query_text)
        results = self._collection.query(
            query_embeddings=[embedding],
            n_results=min(top_k, self._collection.count() or 1),
            include=["documents", "metadatas", "distances"],
        )
        hits = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            hits.append({
                "text": doc,
                "source": meta.get("source", ""),
                "chunk_index": int(meta.get("chunk_index", 0)),
                "metadata": meta,
                "score": 1.0 - dist,   # cosine distance → similarity
                "retrieval_type": "dense",
            })
        return hits

    def count(self) -> int:
        return self._collection.count()

    def list_sources(self) -> list[str]:
        if self._collection.count() == 0:
            return []
        all_meta = self._collection.get(include=["metadatas"])["metadatas"]
        return sorted({m.get("source", "") for m in all_meta})

    def delete_source(self, source: str) -> int:
        results = self._collection.get(where={"source": source})
        ids = results["ids"]
        if ids:
            self._collection.delete(ids=ids)
        return len(ids)
