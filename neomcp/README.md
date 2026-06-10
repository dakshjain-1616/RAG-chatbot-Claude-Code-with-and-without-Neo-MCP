# 📚 RAG Chatbot System

A general-purpose Retrieval-Augmented Generation (RAG) chatbot that runs fully locally on CPU. Ingests documents, retrieves relevant context via hybrid search, generates cited answers using local LLMs, and auto-tunes its parameters.

## Features

- **Multi-format document ingestion**: PDF, DOCX, TXT, Markdown, HTML, CSV, JSON
- **Hybrid search**: Dense embeddings (sentence-transformers) + BM25 sparse retrieval fused with Reciprocal Rank Fusion (RRF)
- **Cross-encoder reranking**: Improves retrieval precision using `ms-marco-MiniLM-L6-v2`
- **Local LLM generation**: Uses Qwen2.5-1.5B-Instruct (configurable) for fully offline operation
- **Source citations**: Every answer cites its sources with document name and chunk reference
- **Evaluation framework**: Retrieval metrics (Precision@K, Recall@K, MRR, NDCG) + generation metrics via RAGAS
- **Auto-tuning**: Grid search over chunk size, overlap, top_k, hybrid weight, rerank top_k to find optimal configuration
- **CLI interface**: Simple commands for ingest, ask, chat, evaluate, tune
- **Web UI**: Gradio-based chat interface with file upload and citation display

## Requirements

- **Python**: 3.10+
- **RAM**: 8GB minimum (16GB recommended for Qwen2.5-1.5B-Instruct)
- **Disk**: 10GB free for models and dependencies
- **No GPU required** (CPU-only compatible)

## Installation

```bash
# Clone or navigate to the project
cd /home/azureuser/compCasestudy1/task2/neomcp

# Quick setup (creates venv, installs deps, generates sample docs)
bash run.sh

# Or manually:
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python3 main.py setup
```

## Usage

### Command Line

```bash
# Ingest documents from input_docs/
python main.py ingest

# Ask a question
python main.py ask "What is artificial intelligence?"

# Interactive chat mode
python main.py chat

# Run evaluation on test queries
python main.py evaluate

# Auto-tune parameters
python main.py tune

# Launch web UI
python main.py webui

# Full setup (generate docs + ingest)
python main.py setup
```

### Web UI

```bash
python main.py webui
# Opens at http://localhost:7860
```

Features:
- Chat interface with message history
- Upload documents via the Upload tab
- View current configuration in the Config tab
- See knowledge base statistics in the Stats tab

## Architecture

```
input_docs/ → ingestion.py → chunks + metadata
                              ↓
                       embeddings.py (sentence-transformers)
                              ↓
                        vector_store.py (ChromaDB + BM25 index)
                              ↓
         retrieval.py (hybrid search → RRF fusion → reranking)
                              ↓
         generation.py (Qwen2.5-1.5B / OpenRouter → cited answer)
                              ↓
               cli.py / app.py (Gradio web UI) ← user
```

Plus:
- `evaluation.py` — Retrieval and generation metrics
- `auto_tune.py` — Grid search over parameters

## Configuration

Edit `config/default_config.json`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| chunk_size | 512 | Characters per chunk |
| overlap | 64 | Character overlap between chunks |
| top_k | 10 | Number of chunks to retrieve |
| hybrid_weight | 0.5 | Balance between dense (1.0) and sparse (0.0) search |
| rerank_top_k | 20 | Candidates to consider for reranking |
| use_local_llm | true | Use local HuggingFace model |
| llm_model_name | Qwen/Qwen2.5-1.5B-Instruct | Model for generation |

## Supported Document Types

| Format | Extension | Library |
|--------|-----------|---------|
| PDF | .pdf | PyMuPDF (fitz) |
| Word | .docx | python-docx |
| Text | .txt | Built-in |
| Markdown | .md | markdown |
| HTML | .html | BeautifulSoup |
| CSV | .csv | Built-in |
| JSON | .json | Built-in |

## Project Structure

```
├── app.py              # Gradio web UI
├── auto_tune.py        # Auto-tuning module
├── cli.py              # CLI interface
├── config.py           # Configuration management
├── config/
│   └── default_config.json
├── embeddings.py       # Embedding model wrapper
├── eval_queries.json   # Evaluation test queries
├── evaluation.py       # Evaluation framework
├── generation.py       # LLM generation with citations
├── ingestion.py        # Document parsing and chunking
├── input_docs/         # Place documents here
├── main.py             # Unified entrypoint
├── requirements.txt    # Python dependencies
├── retrieval.py        # Retrieval pipeline
├── run.sh              # Quick start script
└── vector_store.py     # ChromaDB + BM25 store
```

## License

Apache 2.0