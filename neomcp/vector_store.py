"""Vector store module for the RAG chatbot system.

Provides a VectorStore class that wraps ChromaDB persistent client with
BM25 index using rank_bm25. Supports hybrid search with RRF fusion.
"""

import json
import os
import pickle
from typing import Any, Dict, List, Optional, Tuple

import chromadb
import numpy as np
from chromadb.config import Settings
from rank_bm25 import BM25Okapi

from embeddings import EmbeddingModel
from ingestion import Chunk


class VectorStore:
    """Vector store combining ChromaDB (dense) and BM25 (sparse) retrieval.

    Uses Reciprocal Rank Fusion (RRF) to combine dense and sparse results.
    """

    def __init__(
        self,
        persist_directory: str,
        collection_name: str = "rag_docs",
        embedding_model: Optional[EmbeddingModel] = None,
    ):
        """Initialize the vector store.

        Args:
            persist_directory: Directory to persist ChromaDB data.
            collection_name: Name of the ChromaDB collection.
            embedding_model: EmbeddingModel instance. Creates default if None.
        """
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        self.embedding_model = embedding_model or EmbeddingModel()

        # Create persist directory
        os.makedirs(persist_directory, exist_ok=True)

        # Initialize ChromaDB
        self.chroma_client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(anonymized_telemetry=False),
        )

        # Get or create collection
        try:
            self.collection = self.chroma_client.get_collection(
                name=collection_name,
                embedding_function=None,
            )
            count = self.collection.count()
            print(f"Loaded existing collection '{collection_name}' with {count} documents")
        except Exception:
            self.collection = self.chroma_client.create_collection(
                name=collection_name,
                embedding_function=None,
                metadata={"hnsw:space": "cosine"},
            )
            print(f"Created new collection '{collection_name}'")

        # BM25 index (lazily initialized)
        self._bm25: Optional[BM25Okapi] = None
        self._bm25_chunks: List[Dict[str, Any]] = []
        self._bm25_index_path = os.path.join(persist_directory, f"{collection_name}_bm25.pkl")

        # Try to load existing BM25 index
        self._load_bm25_index()

    def _tokenize(self, text: str) -> List[str]:
        """Simple tokenizer for BM25."""
        return text.lower().split()

    def _build_bm25_index(self, chunks: List[Chunk]) -> None:
        """Build BM25 index from chunks."""
        tokenized_corpus = [self._tokenize(c.text) for c in chunks]
        self._bm25 = BM25Okapi(tokenized_corpus)
        self._bm25_chunks = [{"text": c.text, "metadata": c.metadata} for c in chunks]
        self._save_bm25_index()

    def _save_bm25_index(self) -> None:
        """Save BM25 index to disk."""
        try:
            with open(self._bm25_index_path, "wb") as f:
                pickle.dump({
                    "chunks": self._bm25_chunks,
                    "bm25_params": {"k1": 1.5, "b": 0.75},
                }, f)
        except Exception as e:
            print(f"Warning: Could not save BM25 index: {e}")

    def _load_bm25_index(self) -> bool:
        """Load BM25 index from disk if exists."""
        if not os.path.exists(self._bm25_index_path):
            return False

        try:
            with open(self._bm25_index_path, "rb") as f:
                data = pickle.load(f)
            self._bm25_chunks = data["chunks"]
            tokenized_corpus = [self._tokenize(c["text"]) for c in self._bm25_chunks]
            self._bm25 = BM25Okapi(tokenized_corpus)
            print(f"Loaded BM25 index with {len(self._bm25_chunks)} documents")
            return True
        except Exception as e:
            print(f"Warning: Could not load BM25 index: {e}")
            return False

    def add_chunks(self, chunks: List[Chunk]) -> int:
        """Add chunks to both ChromaDB and BM25 index.

        Args:
            chunks: List of Chunk objects to add.

        Returns:
            Number of chunks added.
        """
        if not chunks:
            return 0

        # Prepare data for ChromaDB
        ids = []
        texts = []
        metadatas = []
        chunk_texts_for_bm25 = []

        for i, chunk in enumerate(chunks):
            chunk_id = f"{chunk.metadata.get('source_file', 'unknown')}_{chunk.metadata.get('chunk_index', i)}_{i}"
            ids.append(chunk_id)
            texts.append(chunk.text)
            metadatas.append(chunk.metadata)
            chunk_texts_for_bm25.append(chunk)

        # Generate embeddings
        print(f"Generating embeddings for {len(texts)} chunks...")
        embeddings = self.embedding_model.encode(texts, show_progress=True)

        # Add to ChromaDB in batches to avoid memory issues
        batch_size = 100
        for start_idx in range(0, len(ids), batch_size):
            end_idx = min(start_idx + batch_size, len(ids))
            self.collection.add(
                ids=ids[start_idx:end_idx],
                embeddings=embeddings[start_idx:end_idx].tolist(),
                documents=texts[start_idx:end_idx],
                metadatas=metadatas[start_idx:end_idx],
            )

        # Build BM25 index
        self._build_bm25_index(chunk_texts_for_bm25)

        print(f"Added {len(chunks)} chunks to vector store")
        return len(chunks)

    def _rrf_score(
        self,
        dense_results: List[Tuple[str, float, str, Dict]],
        sparse_results: List[Tuple[str, float, str, Dict]],
        k: int = 60,
    ) -> List[Tuple[str, float, str, Dict]]:
        """Combine dense and sparse results using Reciprocal Rank Fusion.

        Args:
            dense_results: List of (id, score, text, metadata) from dense search.
            sparse_results: List of (id, score, text, metadata) from sparse search.
            k: RRF constant (default 60).

        Returns:
            Fused and sorted list of (id, score, text, metadata).
        """
        # Build rank maps
        rrf_scores: Dict[str, float] = {}

        for rank, (doc_id, _, text, metadata) in enumerate(dense_results):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)

        for rank, (doc_id, _, text, metadata) in enumerate(sparse_results):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)

        # Build result lookup
        result_map: Dict[str, Tuple[str, str, Dict]] = {}
        for doc_id, _, text, metadata in dense_results:
            result_map[doc_id] = (text, metadata)
        for doc_id, _, text, metadata in sparse_results:
            if doc_id not in result_map:
                result_map[doc_id] = (text, metadata)

        # Sort by RRF score (descending)
        sorted_ids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)

        results = []
        for doc_id in sorted_ids:
            text, metadata = result_map.get(doc_id, ("", {}))
            results.append((doc_id, rrf_scores[doc_id], text, metadata))

        return results

    def search_dense(
        self, query: str, top_k: int = 10
    ) -> List[Tuple[str, float, str, Dict]]:
        """Search using dense embeddings only.

        Args:
            query: Query string.
            top_k: Number of results to return.

        Returns:
            List of (id, score, text, metadata) tuples.
        """
        query_embedding = self.embedding_model.encode_query(query)

        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k,
        )

        ids = results["ids"][0] if results["ids"] else []
        distances = results["distances"][0] if results["distances"] else []
        documents = results["documents"][0] if results["documents"] else []
        metadatas = results["metadatas"][0] if results["metadatas"] else []

        # Convert distance to similarity score (cosine distance -> similarity)
        output = []
        for i in range(len(ids)):
            score = 1.0 - distances[i] if distances else 0.0
            output.append((ids[i], score, documents[i], metadatas[i]))

        return output

    def search_sparse(
        self, query: str, top_k: int = 10
    ) -> List[Tuple[str, float, str, Dict]]:
        """Search using BM25 (sparse) only.

        Args:
            query: Query string.
            top_k: Number of results to return.

        Returns:
            List of (id, score, text, metadata) tuples.
        """
        if self._bm25 is None or not self._bm25_chunks:
            return []

        tokenized_query = self._tokenize(query)
        scores = self._bm25.get_scores(tokenized_query)

        # Get top-k indices
        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                chunk = self._bm25_chunks[idx]
                doc_id = f"bm25_{idx}"
                results.append((doc_id, float(scores[idx]), chunk["text"], chunk["metadata"]))

        return results

    def hybrid_search(
        self, query: str, top_k: int = 10, alpha: float = 0.5
    ) -> List[Tuple[str, float, str, Dict]]:
        """Hybrid search combining dense and sparse retrieval with RRF fusion.

        Args:
            query: Query string.
            top_k: Number of results to return.
            alpha: Weight for dense vs sparse results.
                   alpha=1.0 = dense only, alpha=0.0 = sparse only.
                   Note: RRF is used regardless of alpha; alpha controls
                   how many results to fetch from each method.

        Returns:
            List of (id, rrf_score, text, metadata) tuples sorted by relevance.
        """
        # Determine how many results to fetch from each method
        dense_k = max(top_k, int(top_k * alpha * 2))
        sparse_k = max(top_k, int(top_k * (1 - alpha) * 2))

        dense_results = self.search_dense(query, top_k=dense_k)
        sparse_results = self.search_sparse(query, top_k=sparse_k)

        # Fuse with RRF
        fused = self._rrf_score(dense_results, sparse_results)

        return fused[:top_k]

    def get_all_chunks(self) -> List[Dict[str, Any]]:
        """Retrieve all chunks from the collection.

        Returns:
            List of dicts with 'text', 'metadata', and 'id' keys.
        """
        all_data = self.collection.get()
        chunks = []
        for i in range(len(all_data["ids"])):
            chunks.append({
                "id": all_data["ids"][i],
                "text": all_data["documents"][i] if all_data["documents"] else "",
                "metadata": all_data["metadatas"][i] if all_data["metadatas"] else {},
            })
        return chunks

    def count(self) -> int:
        """Get the number of documents in the collection."""
        return self.collection.count()

    def clear(self) -> None:
        """Clear all data from the collection and BM25 index."""
        try:
            self.chroma_client.delete_collection(self.collection_name)
            self.collection = self.chroma_client.create_collection(
                name=self.collection_name,
                embedding_function=None,
                metadata={"hnsw:space": "cosine"},
            )
        except Exception as e:
            print(f"Warning: Could not clear collection: {e}")

        self._bm25 = None
        self._bm25_chunks = []
        if os.path.exists(self._bm25_index_path):
            os.remove(self._bm25_index_path)
        print("Vector store cleared")

    def delete_collection(self) -> None:
        """Delete the entire collection (useful for re-indexing)."""
        try:
            self.chroma_client.delete_collection(self.collection_name)
            print(f"Deleted collection '{self.collection_name}'")
        except Exception as e:
            print(f"Warning: Could not delete collection: {e}")

        self._bm25 = None
        self._bm25_chunks = []
        if os.path.exists(self._bm25_index_path):
            os.remove(self._bm25_index_path)


def create_vector_store(
    persist_directory: str = None,
    collection_name: str = "rag_docs",
) -> VectorStore:
    """Create or load a vector store with default settings.

    Args:
        persist_directory: Directory for ChromaDB persistence.
        collection_name: Name of the ChromaDB collection.

    Returns:
        VectorStore instance.
    """
    if persist_directory is None:
        persist_directory = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "chroma_db"
        )
    return VectorStore(
        persist_directory=persist_directory,
        collection_name=collection_name,
    )


if __name__ == "__main__":
    import argparse
    from ingestion import DocumentIngestor

    parser = argparse.ArgumentParser(description="Vector store test")
    parser.add_argument("--ingest", action="store_true", help="Ingest documents and add to store")
    parser.add_argument("--query", type=str, default=None, help="Search query")
    parser.add_argument("--dir", type=str, default=None, help="Document directory")
    parser.add_argument("--alpha", type=float, default=0.5, help="Hybrid search weight")
    parser.add_argument("--top-k", type=int, default=10, help="Number of results")

    args = parser.parse_args()
    project_root = os.path.dirname(os.path.abspath(__file__))

    store = create_vector_store(
        persist_directory=os.path.join(project_root, "chroma_db"),
    )

    if args.ingest:
        doc_dir = args.dir or os.path.join(project_root, "input_docs")
        ingestor = DocumentIngestor(chunk_size=512, overlap=64)
        chunks = ingestor.ingest_directory(doc_dir)
        if chunks:
            store.add_chunks(chunks)
        print(f"\nStore now has {store.count()} documents")

    if args.query:
        print(f"\n=== Hybrid Search: '{args.query}' (alpha={args.alpha}) ===")
        results = store.hybrid_search(args.query, top_k=args.top_k, alpha=args.alpha)
        print(f"Found {len(results)} results:")
        for i, (doc_id, score, text, metadata) in enumerate(results):
            print(f"\nResult {i+1} (score={score:.4f}):")
            print(f"  Source: {metadata.get('source_file', 'unknown')}")
            print(f"  Text: {text[:200]}...")

    if not args.ingest and not args.query:
        print("Usage: python vector_store.py [--ingest] [--query 'question']")
        print(f"Store status: {store.count()} documents in collection")
        if store.count() > 0:
            print("\nTesting hybrid search:")
            results = store.hybrid_search("artificial intelligence machine learning", top_k=3, alpha=0.5)
            for i, (doc_id, score, text, metadata) in enumerate(results):
                print(f"  {i+1}. [{metadata.get('source_file', '?')}] score={score:.4f}: {text[:80]}...")