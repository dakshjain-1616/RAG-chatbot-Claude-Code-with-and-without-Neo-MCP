#!/usr/bin/env python3
"""FastAPI REST server for the RAG chatbot.

Start with: uvicorn api:app --reload
Or:         python api.py
"""
import os
import sys
import tempfile
from pathlib import Path
from typing import AsyncIterator

import uvicorn
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).parent))

app = FastAPI(title="RAG Chatbot API", version="1.0")

# Lazy-loaded globals
_chain = None
_vector_store = None
_bm25_index = None
_cfg = None


def _get_chain():
    global _chain, _vector_store, _bm25_index, _cfg
    if _chain is None:
        from src.config import get_config
        from rag_core import build_chain, build_components
        _cfg = get_config()
        _chain = build_chain(_cfg)
        _, _vector_store, _bm25_index, _ = build_components(_cfg)
    return _chain


# ── Request/Response models ────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    question: str
    top_k: int = 6
    use_hyde: bool = False
    use_multi_query: bool = False
    stream: bool = False


class ChatResponse(BaseModel):
    answer: str
    citations: list[dict]
    query: str


class IngestResponse(BaseModel):
    message: str
    chunks_added: int
    total_chunks: int


class DocumentsResponse(BaseModel):
    sources: list[str]
    total_chunks: int


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok", "version": "1.0"}


@app.get("/documents", response_model=DocumentsResponse)
async def list_documents():
    chain = _get_chain()
    vs = _vector_store
    return DocumentsResponse(
        sources=vs.list_sources() if vs else [],
        total_chunks=vs.count() if vs else 0,
    )


@app.post("/ingest", response_model=IngestResponse)
async def ingest_file(file: UploadFile = File(...)):
    """Upload and ingest a single document."""
    from src.config import get_config
    from src.ingestion.chunker import chunk_documents
    from src.ingestion.loaders import load_document
    from rag_core import build_components

    suffix = Path(file.filename or "upload.txt").suffix
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        cfg = get_config()
        embedder, vs, bm25, _ = build_components(cfg)
        docs = load_document(tmp_path)
        chunks = chunk_documents(
            docs,
            chunk_size=cfg.chunking.chunk_size,
            chunk_overlap=cfg.chunking.chunk_overlap,
        )
        # Fix source name to original filename
        for c in chunks:
            c.source = file.filename or c.source

        vs.add_chunks(chunks)
        bm25.add_chunks(chunks)
        bm25.save(cfg.bm25_path)

        # Invalidate cached chain
        global _chain
        _chain = None

        return IngestResponse(
            message=f"Ingested {file.filename}",
            chunks_added=len(chunks),
            total_chunks=vs.count(),
        )
    finally:
        os.unlink(tmp_path)


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """Get a non-streamed answer."""
    chain = _get_chain()
    chain.retriever.top_k = req.top_k
    chain.use_hyde = req.use_hyde
    chain.use_multi_query = req.use_multi_query

    try:
        result = chain.invoke(req.question)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return ChatResponse(
        answer=result["answer"],
        citations=result["citations"],
        query=result["query"],
    )


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    """Stream answer tokens as Server-Sent Events."""
    chain = _get_chain()
    chain.retriever.top_k = req.top_k
    chain.use_hyde = req.use_hyde
    chain.use_multi_query = req.use_multi_query

    async def generate():
        try:
            for token in chain.stream(req.question):
                yield f"data: {token}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as e:
            yield f"data: [ERROR] {e}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


@app.post("/evaluate")
async def run_evaluation(test_cases: list[dict] | None = None, n: int = 5):
    """Run RAG evaluation. Optionally provide test_cases or auto-generate n cases."""
    from src.config import get_config
    from src.evaluation.metrics import RAGEvaluator
    from src.improvement.optimizer import RetrievalOptimizer
    from rag_core import build_components, build_chain

    cfg = get_config()
    _, vs, _, _ = build_components(cfg)

    if vs.count() == 0:
        raise HTTPException(400, "No documents indexed.")

    if not test_cases:
        optimizer = RetrievalOptimizer(log_path=cfg.log_path)
        raw = vs._collection.get(include=["documents", "metadatas"])
        chunk_dicts = [{"text": d, "source": m.get("source", "")} for d, m in zip(raw["documents"], raw["metadatas"])]
        test_cases = optimizer.generate_test_cases(chunk_dicts, n=n)

    chain = build_chain(cfg)
    evaluator = RAGEvaluator(model=cfg.evaluation.model)
    return evaluator.run_benchmark(test_cases, chain)


if __name__ == "__main__":
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
