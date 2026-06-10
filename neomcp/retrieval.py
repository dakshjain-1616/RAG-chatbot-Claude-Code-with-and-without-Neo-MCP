"""Retrieval pipeline for the RAG chatbot system.

Combines hybrid search → RRF fusion → optional query expansion → 
optional HyDE → cross-encoder reranking into a single pipeline.
"""

import copy
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from config import get_config
from embeddings import EmbeddingModel
from vector_store import VectorStore


class RetrievalPipeline:
    """Full retrieval pipeline with optional HyDE and cross-encoder reranking."""

    def __init__(
        self,
        vector_store: VectorStore,
        embedding_model: Optional[EmbeddingModel] = None,
        reranker_model_name: str = "cross-encoder/ms-marco-MiniLM-L6-v2",
        top_k: int = 10,
        rerank_top_k: int = 20,
        hybrid_weight: float = 0.5,
        expansion_enabled: bool = False,
        hyde_enabled: bool = False,
        llm_generate_fn=None,
    ):
        """Initialize the retrieval pipeline.

        Args:
            vector_store: VectorStore instance with indexed documents.
            embedding_model: Embedding model (optional, uses store's model).
            reranker_model_name: Cross-encoder model for reranking.
            top_k: Number of final results to return.
            rerank_top_k: Number of candidates to consider for reranking.
            hybrid_weight: Weight for dense vs sparse search (0=sparse, 1=dense).
            expansion_enabled: Whether to expand query into variants.
            hyde_enabled: Whether to use Hypothetical Document Embeddings.
            llm_generate_fn: Function to generate text for expansion/HyDE.
                             Signature: (prompt: str) -> str
        """
        self.vector_store = vector_store
        self.embedding_model = embedding_model or vector_store.embedding_model
        self.reranker_model_name = reranker_model_name
        self.top_k = top_k
        self.rerank_top_k = rerank_top_k
        self.hybrid_weight = hybrid_weight
        self.expansion_enabled = expansion_enabled
        self.hyde_enabled = hyde_enabled
        self.llm_generate_fn = llm_generate_fn

        # Lazy-loaded reranker
        self._reranker = None

    def _load_reranker(self):
        """Lazy-load the cross-encoder reranker model."""
        if self._reranker is None:
            print(f"Loading reranker model: {self.reranker_model_name}")
            try:
                from sentence_transformers import CrossEncoder
                self._reranker = CrossEncoder(
                    self.reranker_model_name,
                    device="cpu",
                )
            except Exception as e:
                print(f"Warning: Could not load reranker: {e}")
                self._reranker = None
        return self._reranker

    def expand_query(self, query: str) -> List[str]:
        """Generate query variants using the LLM.

        Args:
            query: Original query string.

        Returns:
            List of query variants including the original.
        """
        variants = [query]

        if not self.llm_generate_fn:
            return variants

        prompt = (
            f"Given the following user question, generate 2 alternative phrasings "
            f"that capture the same information need. Return each on a new line.\n\n"
            f"Question: {query}\n\n"
            f"Alternative phrasings:"
        )

        try:
            response = self.llm_generate_fn(prompt)
            # Extract alternative queries from response
            lines = [l.strip().lstrip("0123456789.-) ") for l in response.strip().split("\n") if l.strip()]
            for line in lines[:2]:
                if line and len(line) > 5 and line != query:
                    variants.append(line)
        except Exception as e:
            print(f"  Query expansion failed: {e}")

        return variants[:3]  # Original + max 2 variants

    def hyde_generate(self, query: str) -> Optional[str]:
        """Generate a hypothetical document for the query.

        Args:
            query: Query string.

        Returns:
            Hypothetical document text, or None if generation fails.
        """
        if not self.llm_generate_fn:
            return None

        prompt = (
            f"Write a short paragraph that would answer the following question. "
            f"Make it factual and informative.\n\n"
            f"Question: {query}\n\n"
            f"Answer paragraph:"
        )

        try:
            response = self.llm_generate_fn(prompt)
            if response and len(response.strip()) > 20:
                return response.strip()
        except Exception as e:
            print(f"  HyDE generation failed: {e}")

        return None

    def retrieve(
        self, query: str, top_k: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """Run the full retrieval pipeline.

        Steps:
        1. (Optional) Query expansion - generate variants
        2. (Optional) HyDE - generate hypothetical document
        3. Hybrid search for each query variant
        4. Merge and deduplicate results
        5. (Optional) Cross-encoder reranking
        6. Return top-k results

        Args:
            query: Query string.
            top_k: Override for number of results to return.

        Returns:
            List of dicts with keys: text, metadata, score, source
        """
        k = top_k or self.top_k

        # Step 1: Get query variants
        queries = [query]

        if self.expansion_enabled:
            expanded = self.expand_query(query)
            if len(expanded) > 1:
                queries = expanded
                print(f"  Expanded query into {len(queries)} variants: {queries}")

        # Step 2: HyDE
        hyde_text = None
        if self.hyde_enabled:
            hyde_text = self.hyde_generate(query)
            if hyde_text:
                print(f"  Generated HyDE document ({len(hyde_text)} chars)")

        # Step 3: Search with each variant
        all_results = []
        seen_ids = set()

        for q in queries:
            # Use hyde_text as query embedding if enabled
            if hyde_text and q == query:
                # Search using HyDE embedding
                hyde_embedding = self.embedding_model.encode_query(hyde_text)
                results = self._search_with_embedding(
                    hyde_embedding, q, top_k=max(k * 2, self.rerank_top_k)
                )
            else:
                results = self.vector_store.hybrid_search(
                    q, top_k=max(k * 2, self.rerank_top_k), alpha=self.hybrid_weight
                )

            # Deduplicate by text content
            for doc_id, score, text, metadata in results:
                # Create a content hash for dedup
                content_key = text[:200]
                if content_key not in seen_ids:
                    seen_ids.add(content_key)
                    all_results.append({
                        "id": doc_id,
                        "text": text,
                        "metadata": metadata,
                        "score": float(score),
                        "source": metadata.get("source_file", "unknown"),
                    })

        # Sort by initial score
        all_results.sort(key=lambda x: x["score"], reverse=True)

        # Step 5: Cross-encoder reranking
        reranker = self._load_reranker()
        if reranker and len(all_results) > 1:
            rerank_candidates = all_results[:self.rerank_top_k]
            print(f"  Reranking {len(rerank_candidates)} candidates with cross-encoder...")

            try:
                # Prepare pairs for cross-encoder
                pairs = [(query, r["text"]) for r in rerank_candidates]
                rerank_scores = reranker.predict(pairs, show_progress_bar=False)

                # Update scores
                for i, score in enumerate(rerank_scores):
                    rerank_candidates[i]["score"] = float(score)
                    rerank_candidates[i]["rerank_score"] = float(score)

                # Re-sort by reranker score
                rerank_candidates.sort(key=lambda x: x["score"], reverse=True)

                # Replace top candidates in results
                for i, r in enumerate(rerank_candidates):
                    if i < len(all_results):
                        all_results[i] = r
            except Exception as e:
                print(f"  Reranking failed: {e}")

        return all_results[:k]

    def _search_with_embedding(
        self, embedding: np.ndarray, query_text: str, top_k: int = 20
    ) -> List[Tuple[str, float, str, Dict]]:
        """Search using a pre-computed embedding (for HyDE)."""
        results = self.vector_store.collection.query(
            query_embeddings=[embedding.tolist()],
            n_results=top_k,
        )

        ids = results["ids"][0] if results["ids"] else []
        distances = results["distances"][0] if results["distances"] else []
        documents = results["documents"][0] if results["documents"] else []
        metadatas = results["metadatas"][0] if results["metadatas"] else []

        output = []
        for i in range(len(ids)):
            score = 1.0 - distances[i] if distances else 0.0
            output.append((ids[i], score, documents[i], metadatas[i]))

        return output

    def retrieve_with_context(
        self, query: str, top_k: Optional[int] = None
    ) -> Tuple[List[Dict[str, Any]], str]:
        """Retrieve results and format as context string for generation.

        Args:
            query: Query string.
            top_k: Number of results.

        Returns:
            Tuple of (results list, formatted context string).
        """
        results = self.retrieve(query, top_k=top_k)

        context_parts = []
        for i, r in enumerate(results):
            source = r["metadata"].get("source_file", "unknown")
            page = r["metadata"].get("page_number", "N/A")
            chunk_idx = r["metadata"].get("chunk_index", "N/A")
            header = f"[Source: {source}, Page/Chunk {page}/{chunk_idx}]"
            context_parts.append(f"{header}\n{r['text']}")

        context = "\n\n".join(context_parts)
        return results, context

    def format_for_prompt(self, query: str, context: str) -> str:
        """Format query and context into a prompt for the LLM.

        Args:
            query: User query.
            context: Retrieved context string.

        Returns:
            Formatted prompt string.
        """
        prompt = f"""You are a helpful assistant that answers questions based on the provided context.

Context:
{context}

Question: {query}

Instructions:
- Answer the question based ONLY on the provided context.
- If the context doesn't contain the answer, say "I couldn't find information about that in the provided documents."
- When using specific information, cite the source using this format: [Source: filename, Page/Chunk N]
- Be concise but thorough.

Answer:"""
        return prompt


def create_retrieval_pipeline(
    config_file: Optional[str] = None,
    llm_generate_fn=None,
) -> RetrievalPipeline:
    """Create a retrieval pipeline from configuration.

    Args:
        config_file: Path to config file.
        llm_generate_fn: Function for LLM text generation.

    Returns:
        Configured RetrievalPipeline instance.
    """
    cfg = get_config(config_file)

    from vector_store import create_vector_store

    store = create_vector_store(
        persist_directory=os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "chroma_db"
        ),
        collection_name=cfg.get("collection_name", "rag_docs"),
    )

    pipeline = RetrievalPipeline(
        vector_store=store,
        embedding_model=None,  # Use store's model
        reranker_model_name=cfg.get(
            "reranker_model_name", "cross-encoder/ms-marco-MiniLM-L6-v2"
        ),
        top_k=cfg.get("top_k", 10),
        rerank_top_k=cfg.get("rerank_top_k", 20),
        hybrid_weight=cfg.get("hybrid_weight", 0.5),
        expansion_enabled=cfg.get("expansion_enabled", False),
        hyde_enabled=cfg.get("hyde_enabled", False),
        llm_generate_fn=llm_generate_fn,
    )

    return pipeline


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Retrieval pipeline test")
    parser.add_argument("--query", type=str, default="What is artificial intelligence?",
                        help="Query to test")
    parser.add_argument("--top-k", type=int, default=5, help="Number of results")
    parser.add_argument("--alpha", type=float, default=0.5, help="Hybrid weight")
    parser.add_argument("--rerank", action="store_true", help="Enable reranking")
    parser.add_argument("--hyde", action="store_true", help="Enable HyDE")
    parser.add_argument("--expansion", action="store_true", help="Enable query expansion")

    args = parser.parse_args()

    print("Creating retrieval pipeline...")
    pipeline = create_retrieval_pipeline()

    # Configure from args
    pipeline.top_k = args.top_k
    pipeline.hybrid_weight = args.alpha
    pipeline.hyde_enabled = args.hyde
    pipeline.expansion_enabled = args.expansion

    print(f"\n=== Retrieval Test ===")
    print(f"Query: '{args.query}'")
    print(f"Config: top_k={args.top_k}, alpha={args.alpha}, "
          f"rerank={args.rerank}, hyde={args.hyde}, expansion={args.expansion}")
    print()

    results = pipeline.retrieve(args.query)
    print(f"\nResults ({len(results)}):")
    for i, r in enumerate(results):
        source = r["metadata"].get("source_file", "unknown")
        print(f"\n  {i+1}. [Score: {r['score']:.4f}] Source: {source}")
        print(f"     Text: {r['text'][:150]}...")