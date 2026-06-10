# RAG Chatbot — Claude Code with and without Neo-MCP

> **Same task. Same Claude. One workflow used Neo-MCP. The other didn't.**
>
> We built a general-purpose RAG chatbot twice using Claude Code — once as a plain interactive session, and once dispatched through [Neo-MCP](https://heyneo.so). The brief was identical. This repo shows what adding Neo-MCP to Claude Code actually changes — not in marketing terms, but in code.

---

![Same Brief. Different Results.](assets/metrics-comparison.svg)

---

## What is Neo-MCP?

[Neo-MCP](https://heyneo.so) is an autonomous agent platform built on top of Claude. Instead of running Claude Code interactively — you at the keyboard, one prompt at a time — Neo-MCP lets you **dispatch a task spec** and have Claude plan, build, and report back unattended. It wraps Claude Code's capabilities with:

- Managed task execution (start, pause, resume, status)
- Parallel build fan-out (run 10+ builds simultaneously)
- Structured reporting (implementation docs, self-review, handover notes)
- Richer defaults (multi-model routing, cost tracking, hybrid retrieval out of the box)

The question this repo answers: **when you let the model work uninterrupted, what does it actually build differently?**

---

## The Two Builds

```
task2/
├── neomcp/       ← Claude Code dispatched through Neo-MCP (autonomous, unattended)
└── claudecode/   ← Claude Code run directly (interactive session, human in the loop)
```

Both folders contain complete, runnable RAG chatbots built from the same brief.

---

## How the Build Happened

![Build Timeline](assets/build-timeline.svg)

| | Without Neo-MCP | With Neo-MCP |
|---|---|---|
| **Human time during build** | Hours (present throughout) | ~1.5 hours (dispatch + review) |
| **Verified on first delivery** | Day 1, all tests green | After a short wiring pass |
| **Lines of source code** | 1,845 | 3,900 |
| **Documentation produced** | README + implementation.md | README + 15-section implementation report |

---

## An AI Engineer's View: Where the Model Went Deeper

When Claude has no one to ask, it has to make its own architectural calls. The neomcp build shows what those calls look like in code. Here are five concrete places where autonomous operation produced measurably richer engineering.

---

### 1 — The Retrieval Pipeline Is More Complete

Both builds independently arrived at hybrid BM25 + dense retrieval fused with RRF. Neither was told to. That convergence alone is evidence it's the correct default for general-purpose RAG.

But *inside* the pipeline, the steps differ significantly:

![Retrieval Pipeline Comparison](assets/pipeline-comparison.svg)

The key difference: neomcp treats reranking as the default production path; claudecode makes it an explicit flag. Cross-encoder reranking consistently improves precision — when no one was asking "should I include this?", the autonomous answer was always yes.

**Interactive** (`claudecode/src/retrieval/retriever.py`):
```python
def retrieve(self, query: str, top_k: int = None, rerank: bool = False):
    dense  = self._vector_store.query(query, n=fetch_k)
    sparse = self._bm25.search(query, n=fetch_k)
    fused  = _rrf_fuse([dense, sparse], [0.7, 0.3])
    if rerank and len(fused) > 1:   # skipped unless caller passes rerank=True
        fused = self._rerank(fused, query)
    return fused[:top_k]
```

**Autonomous** (`neomcp/retrieval.py`):
```python
def retrieve(self, query: str, top_k: int = None, ...):
    queries = self.expand_query(query)           # 3 variants via LLM
    if use_hyde:
        queries[0] = self.hyde_generate(query)   # embed hypothetical answer
    all_results = []
    for q in queries:
        all_results.extend(self.vector_store.hybrid_search(q, top_k=fetch_k))
    # Dedup by content hash (text[:200] fingerprint)
    seen, deduped = set(), []
    for r in all_results:
        if r["text"][:200] not in seen:
            seen.add(r["text"][:200]); deduped.append(r)
    # Always runs — not opt-in
    if self.config.get("use_reranking", True):
        deduped = self._rerank_results(deduped[:self.rerank_top_k], query)
    return deduped[:top_k]
```

---

### 2 — Auto-Tuning Covers the Full Parameter Space

![Auto-tuning Comparison](assets/autotuning-comparison.svg)

**Interactive** — A/B over chunk sizes only:
```python
# claudecode/src/improvement/optimizer.py
def tune_chunk_sizes(self, sizes=[256, 512, 768, 1024, 1536]):
    # Score = avg top-1 cosine similarity  ·  1 free parameter  ·  5 configs
```

**Autonomous** — full grid search across 5 parameters:
```python
# neomcp/auto_tune.py
GRID_SEARCH_PARAMS = {
    "chunk_size":    [256, 512, 1024],
    "overlap":       [0, 64, 128],
    "top_k":         [3, 5, 10],
    "hybrid_weight": [0.3, 0.5, 0.7],
    "rerank_top_k":  [10, 20],
}
# 162 configs · composite score = 0.4·recall + 0.3·faithfulness + 0.3·relevancy
# Best config → config/best_config.json (auto-loaded at runtime)
```

The autonomous build interpreted "improve retrieval quality automatically" as: run a comprehensive grid search and persist the winner. The interactive build interpreted it as: A/B test chunk sizes. Both are valid; one covers far more ground.

---

### 3 — The Whole System Runs Offline

**Interactive** — wraps the Anthropic API (best reasoning, requires API key):
```python
# claudecode/src/generation/chain.py
self._client = anthropic.Anthropic()   # ANTHROPIC_API_KEY required
with self._client.messages.stream(model="claude-opus-4-8", thinking={"type": "adaptive"}, ...) as stream:
    for text in stream.text_stream: yield text
```

**Autonomous** — Qwen2.5-0.5B-Instruct, fully local, zero dependencies:
```python
# neomcp/generation.py — lazy-loaded, runs on CPU
self._model = AutoModelForCausalLM.from_pretrained(
    self.model_name, torch_dtype="auto", low_cpu_mem_usage=True)
```

No API key. No network calls at inference time. No rate limits. Works in air-gapped environments. The autonomous build had to consider the full range of deployment targets — enterprise data residency, on-prem clusters, offline use. So it defaulted to the option that works everywhere.

The tradeoff: Claude claude-opus-4-8 with adaptive thinking is significantly better for complex reasoning. For qualitative Q&A over rich documents, the interactive build wins on answer quality.

---

### 4 — The Evaluation Suite Is Broader and Ships Ready to Use

| | Interactive (`claudecode/`) | Autonomous (`neomcp/`) |
|---|---|---|
| **Metrics** | faithfulness, answer_relevance, context_recall | P@K, R@K, MRR, NDCG + RAGAS (8 total) |
| **Judge** | Claude-as-judge (deep signal, API cost) | Deterministic metrics first, RAGAS optional |
| **Evaluation set** | Auto-generated on first run | `eval_queries.json` shipped with repo |
| **CI-safe** | No (requires API call per metric) | Yes (retrieval metrics are free) |

Running `python main.py evaluate` on a fresh clone of neomcp returns real numbers immediately. No setup, no API key, no test generation step.

---

### 5 — A Gradio UI Appeared Without Being Asked

Nowhere in the brief does it say "build a web UI."

```python
# neomcp/app.py — exists, fully functional
python main.py webui  # → http://localhost:7860
```

The interactive session didn't build a UI because I didn't think to ask for one. The autonomous session built one because it's the obvious completion of "build a chatbot." A chatbot without a UI is a library. With a UI it's a product. The autonomous model responded to *intent*, not just explicit instructions.

---

## Both Independently Chose Hybrid Retrieval

Neither implementation was told how to do retrieval. Both landed on the same design:

```mermaid
flowchart LR
    Q["User Query"]
    Q --> Dense["Dense search\nChromaDB cosine"]
    Q --> Sparse["Sparse search\nBM25 lexical"]
    Dense --> RRF["Reciprocal Rank Fusion\nk=60"]
    Sparse --> RRF
    RRF --> Top["Top-K chunks + citations"]

    style RRF fill:#6C3CFF,color:#fff
    style Q fill:#1A1A2E,color:#fff
```

> **Why this matters:** pure dense search misses exact-match queries; pure BM25 misses semantic meaning. RRF fusion handles both without score normalisation between the two systems. The convergence on this design — independently, with no coordination — is strong evidence it is the correct default for general-purpose RAG.

---

## Full Feature Comparison

| | Without Neo-MCP (`claudecode/`) | With Neo-MCP (`neomcp/`) |
|---|---|---|
| **LLM** | Claude claude-opus-4-8, adaptive thinking | Qwen2.5-0.5B local, fully offline |
| **API key required** | Yes (`ANTHROPIC_API_KEY`) | No |
| **Embedding** | `all-MiniLM-L6-v2` | `all-MiniLM-L6-v2` |
| **Sparse retrieval** | BM25 (`rank_bm25`) | BM25 (`rank_bm25`) |
| **Dense retrieval** | ChromaDB cosine | ChromaDB cosine |
| **Fusion** | RRF | RRF (explicit rank maps) |
| **Reranking** | `ms-marco-MiniLM-L6-v2`, opt-in | `ms-marco-MiniLM-L6-v2`, always on |
| **Query transforms** | HyDE, multi-query, rewriting | HyDE, multi-query, expansion |
| **Deduplication** | By source+chunk_index key | By text content hash (`text[:200]`) |
| **Auto-tuning** | A/B chunk sizes (1 param, 5 configs) | Grid search (5 params, 162 configs) |
| **Evaluation** | LLM-as-judge (3 metrics) | P@K, R@K, MRR, NDCG + RAGAS (8 metrics) |
| **Built-in eval set** | Auto-generated on first run | Shipped with repo |
| **REST API** | FastAPI + SSE streaming | No |
| **Web UI** | No | Gradio (`python main.py webui`) |
| **Source lines** | ~1,845 | ~3,900 |

---

## The Tradeoff: Breadth vs Integration Discipline

| | Without Neo-MCP | With Neo-MCP |
|---|---|---|
| **Architectural scope** | Conservative (ships what's verified) | Ambitious (ships what's correct by design) |
| **Integration quality on delivery** | High (human-verified at each step) | Medium (requires wiring pass) |
| **Code maintainability** | High (layered `src/`, clear separation) | Medium (flat modules) |
| **Feature breadth** | Focused (REST API, streaming, LLM judge) | Wide (web UI, offline, grid-search tuning) |

The autonomous build reaches further and delivers a more complete system, but the last-mile wiring needs an explicit verification pass because no one was watching during construction. The interactive build verifies as it goes — a human boots the app and runs the eval at each step.

---

## Quick Start

### With Neo-MCP (`neomcp/`) — offline, no API key

```bash
cd neomcp

# One-command setup (creates venv, installs deps, ingests sample docs)
bash run.sh

python main.py ask "What are the main features of this system?"
python main.py chat
python main.py webui      # → http://localhost:7860
python main.py tune       # run grid-search auto-tuning
python main.py evaluate   # run full evaluation suite
```

**Requirements:** Python 3.10+, 8 GB RAM, ~10 GB disk (model weights). No API key.

### Without Neo-MCP (`claudecode/`) — API-backed, streaming

```bash
cd claudecode
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...

python ingest.py documents/
python chat.py                        # interactive streaming chat
python chat.py --hyde                 # HyDE query transform
python chat.py --multi-query          # multi-query retrieval
python api.py                         # REST API → http://localhost:8000/docs
python evaluate.py --n 15
python improve.py analyze
python improve.py tune-chunks --sizes 256,512,1024
```

**Requirements:** Python 3.10+, `ANTHROPIC_API_KEY`.

---

## The Recommended Pipeline

For anything beyond a quick prototype, use Neo-MCP to build and Claude Code to verify:

```mermaid
flowchart LR
    A["Write your spec"] --> B["Dispatch via Neo-MCP\n(hands-off build)"]
    B --> C["Review + short\nverification pass\n~30–60 min"]
    C --> D["Production system\nbroad AND verified"]

    style D fill:#059669,color:#fff
```

1. **Neo-MCP dispatch** — get the full scaffold with production defaults (cross-encoder always on, grid-search tuning, web UI, offline support) without spending your afternoon on it
2. **Verification pass** — boot the app, run the eval, wire any loose seams
3. **Ship** — you have Neo's breadth and Claude Code's integration discipline in one system

This is exactly the path this project took.

---

## Detailed Implementation Notes

- [`neomcp/implementation.md`](neomcp/implementation.md) — design decisions, architecture, retrieval pipeline, auto-tuning approach
- [`claudecode/implementation.md`](claudecode/implementation.md) — environment assessment, architectural decisions, phase-by-phase walk-through, testing approach
- [`blog.md`](blog.md) — full narrative walkthrough of both builds from an AI engineer's perspective

---

## Repo Structure

```
task2/
├── README.md                  ← This file
├── blog.md                    ← Full narrative comparison
├── LICENSE
├── .gitignore
├── assets/                    ← SVG infographics
│   ├── metrics-comparison.svg
│   ├── pipeline-comparison.svg
│   ├── build-timeline.svg
│   └── autotuning-comparison.svg
│
├── neomcp/                    ← Claude Code + Neo-MCP (autonomous build)
│   ├── README.md
│   ├── implementation.md
│   ├── requirements.txt
│   ├── .env.example
│   ├── run.sh                 ← one-command setup
│   ├── main.py                ← unified CLI entry point
│   ├── cli.py                 ← command implementations
│   ├── config.py
│   ├── ingestion.py
│   ├── embeddings.py
│   ├── vector_store.py        ← ChromaDB + BM25 + RRF
│   ├── retrieval.py           ← 5-step: expand → HyDE → hybrid → dedup → rerank
│   ├── generation.py          ← Qwen2.5 local LLM, citations
│   ├── evaluation.py          ← P@K, R@K, MRR, NDCG, RAGAS
│   ├── auto_tune.py           ← grid search, 5 parameters, 162 configs
│   ├── app.py                 ← Gradio web UI
│   ├── config/
│   │   └── default_config.json
│   ├── eval_queries.json      ← built-in evaluation set
│   └── input_docs/            ← sample documents (7 formats)
│
└── claudecode/                ← Claude Code, interactive session
    ├── README.md
    ├── implementation.md
    ├── requirements.txt
    ├── .env.example
    ├── ingest.py              ← CLI: ingest documents
    ├── chat.py                ← CLI: interactive streaming chat
    ├── evaluate.py            ← CLI: LLM-judge benchmark
    ├── improve.py             ← CLI: log analysis, A/B chunk tuning
    ├── api.py                 ← FastAPI + SSE streaming
    ├── rag_core.py            ← shared component factory
    ├── documents/             ← sample documents
    └── src/
        ├── config.py
        ├── ingestion/
        │   ├── loaders.py     ← PDF, DOCX, MD, HTML, CSV, JSON, TXT
        │   └── chunker.py     ← recursive + semantic chunking
        ├── retrieval/
        │   ├── embedder.py
        │   ├── store.py       ← ChromaDB
        │   ├── bm25.py
        │   └── retriever.py   ← hybrid RRF + optional reranking
        ├── generation/
        │   └── chain.py       ← RAGChain, citations, adaptive thinking, streaming
        ├── evaluation/
        │   └── metrics.py     ← Claude-as-judge (faithfulness, relevance, recall)
        └── improvement/
            └── optimizer.py   ← log analysis, chunk A/B testing
```

---

*Built with [Neo-MCP](https://heyneo.so) and [Claude Code](https://claude.ai/claude-code) · June 2026 · MIT License*
