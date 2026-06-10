# RAG Chatbot

A production-grade Retrieval-Augmented Generation system with hybrid search, citation support, and automatic quality improvement.

## Architecture

```
documents/       ← Drop PDFs, TXTs, MDs, DOCXs here
    ↓
[Ingestion Pipeline]
  Loaders (PDF, MD, TXT, DOCX, HTML, CSV, JSON)
  Recursive Text Splitter (configurable chunk_size / overlap)
    ↓
[Dual Index]
  ChromaDB (dense, cosine similarity) ← sentence-transformers/all-MiniLM-L6-v2
  BM25 (sparse, lexical)
    ↓
[Hybrid Retrieval]
  Reciprocal Rank Fusion (RRF)
  Optional cross-encoder reranking
  Optional query transforms: HyDE, multi-query
    ↓
[Generation]
  Claude claude-opus-4-8 with adaptive thinking
  Inline citations [Source N]
  Streaming support
    ↓
[Evaluation]
  Faithfulness · Answer Relevance · Context Recall
  Claude-as-judge (0–1 scores)
```

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set API key
export ANTHROPIC_API_KEY=your-key

# 3. Ingest documents
python ingest.py documents/

# 4. Chat
python chat.py

# 5. Start REST API
python api.py   # → http://localhost:8000
```

## CLI Reference

### Ingestion
```bash
python ingest.py docs/                            # ingest directory
python ingest.py file.pdf file2.md               # ingest specific files
python ingest.py --chunk-size 256 --overlap 32 docs/  # custom chunk size
python ingest.py --splitter semantic docs/        # semantic chunking
```

### Chat
```bash
python chat.py                    # standard chat
python chat.py --hyde             # HyDE query transformation
python chat.py --multi-query      # multi-query retrieval
python chat.py --rerank           # cross-encoder reranking
python chat.py --top-k 10         # retrieve more chunks
```

### Evaluate
```bash
python evaluate.py                      # auto-generate 10 test cases
python evaluate.py --n 20               # generate 20 test cases
python evaluate.py --test-file tests.json  # use custom test cases
```

### Auto-Improve
```bash
python improve.py analyze         # analyze retrieval logs, get recommendations
python improve.py gen-tests --n 20  # generate synthetic benchmark
python improve.py tune-chunks --sizes 256,512,1024  # A/B test chunk sizes
```

## REST API

```bash
python api.py   # starts on http://localhost:8000
```

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Health check |
| `/documents` | GET | List indexed sources |
| `/ingest` | POST | Upload a document (multipart) |
| `/chat` | POST | Get answer (non-streamed) |
| `/chat/stream` | POST | Stream answer tokens (SSE) |
| `/evaluate` | POST | Run evaluation |

**Chat request:**
```json
{
  "question": "What is the deployment architecture?",
  "top_k": 6,
  "use_hyde": false,
  "use_multi_query": false
}
```

**Chat response:**
```json
{
  "answer": "The system uses... [Source 1] ...",
  "citations": [
    {"number": 1, "source": "architecture.md", "chunk_index": 3, "page": null, "label": "Source 1: architecture.md"}
  ],
  "query": "What is the deployment architecture?"
}
```

## Configuration

Edit `src/config.py` to tune:

```python
ChunkConfig(
    chunk_size=512,     # characters per chunk
    chunk_overlap=64,   # overlap between chunks
)

RetrievalConfig(
    top_k=6,            # chunks to retrieve
    bm25_weight=0.3,    # sparse weight in RRF
    dense_weight=0.7,   # dense weight in RRF
    rerank=False,       # cross-encoder reranking
    use_hyde=False,     # HyDE query transformation
    use_multi_query=False,  # multi-query retrieval
)
```

## Features

- **Multi-format loading**: PDF, TXT, MD, DOCX, HTML, CSV, JSON
- **Smart chunking**: Recursive text splitting with sentence-aware boundaries
- **Hybrid retrieval**: BM25 + dense embeddings fused with Reciprocal Rank Fusion
- **Query transforms**: HyDE, multi-query generation for better recall
- **Citations**: Inline `[Source N]` with source document + page tracking
- **Evaluation**: Faithfulness, answer relevance, context recall (Claude-as-judge)
- **Auto-improvement**: Log analysis, chunk-size A/B testing, synthetic benchmark generation
- **Streaming**: Token-by-token streaming in both CLI and API
- **REST API**: Full FastAPI server with SSE streaming
