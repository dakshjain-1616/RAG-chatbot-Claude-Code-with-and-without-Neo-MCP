"""Shared factory that builds all RAG components from config."""
from __future__ import annotations

from src.config import RAGConfig, get_config
from src.retrieval.bm25 import BM25Index
from src.retrieval.embedder import Embedder
from src.retrieval.retriever import HybridRetriever
from src.retrieval.store import VectorStore


def build_components(cfg: RAGConfig | None = None):
    """Return (embedder, vector_store, bm25_index, retriever)."""
    if cfg is None:
        cfg = get_config()

    embedder = Embedder()
    vector_store = VectorStore(
        collection_name=cfg.collection_name,
        persist_path=cfg.chroma_path,
        embedder=embedder,
    )
    bm25_index = BM25Index.load(cfg.bm25_path)

    retriever = HybridRetriever(
        vector_store=vector_store,
        bm25_index=bm25_index,
        top_k=cfg.retrieval.top_k,
        bm25_weight=cfg.retrieval.bm25_weight,
        dense_weight=cfg.retrieval.dense_weight,
        rerank=cfg.retrieval.rerank,
        log_path=cfg.log_path,
    )
    return embedder, vector_store, bm25_index, retriever


def build_chain(cfg: RAGConfig | None = None):
    """Return a ready-to-use RAGChain."""
    from src.generation.chain import RAGChain

    if cfg is None:
        cfg = get_config()

    _, _, _, retriever = build_components(cfg)
    return RAGChain(
        retriever=retriever,
        model=cfg.generation.model,
        max_tokens=cfg.generation.max_tokens,
        use_hyde=cfg.retrieval.use_hyde,
        use_multi_query=cfg.retrieval.use_multi_query,
        num_variants=cfg.retrieval.num_query_variants,
    )
