# I Built the Same RAG Chatbot Twice — Here's What Claude Code Did Differently When No One Was Watching

*How adding Neo-MCP to Claude Code changed the architecture my AI built — not just the speed*

---

A few weeks ago I started wondering about something that had been nagging at me.

We talk a lot about how much faster AI makes us. But fast at what, exactly? Fast at writing code I already know how to write? Or fast at *figuring out* what to write in the first place?

Because those are different problems. And I suspected the second one was where most of the real leverage was hiding.

So I ran an experiment.

---

## The Setup

I built the same thing twice. A general-purpose RAG chatbot — the kind of thing AI engineers build constantly. Take a folder of documents, index them, answer questions over them with citations. Standard stuff.

The brief was identical both times:

> *"Build a general-purpose RAG chatbot. Requirements: chunking strategy, retrieval pipeline, evaluation framework, citation support. Then improve retrieval quality automatically. General purpose RAG for all documents — you choose the rest."*

The "you choose the rest" was intentional. I wanted to see what each approach *chose* when left to its own judgment.

**Run 1:** Claude Code, interactive session. I'm at the keyboard. Classic pair programming with an AI.

**Run 2:** Claude Code dispatched through [Neo-MCP](https://heyneo.so). I write the spec, hit send, and go do something else for a couple of hours.

Same model. Same base capability. Different workflow.

The results were not what I expected.

---

## The Numbers First

![Same Brief. Different Results.](assets/metrics-comparison.svg)

Those six cards tell the core story. Let me walk through what's behind each one.

---

## How the Build Happened

![Build Timeline](assets/build-timeline.svg)

**Interactive (top lane):** Every architectural decision surfaced as a prompt. What chunking strategy? What retrieval approach? What evaluation method? I answered each one in real time. The system I ended up with is shaped by the decisions I thought to ask about — and also by the ones I didn't.

**Autonomous (bottom lane):** I dispatched the spec and the model worked through the full problem space uninterrupted. Two hours later I had a complete codebase and a 15-section implementation report. The verification pass (wiring loose ends, confirming tests pass) took about 30-60 minutes.

---

## Run 1: Claude Code Interactive

I opened a Claude Code session and started building. The experience was what you'd expect from good AI-assisted development — fast, responsive, collaborative. I made decisions as they came up:

- "What embedding model?" — *all-MiniLM-L6-v2, it's small and good enough*
- "How should I do retrieval?" — *hybrid BM25 + dense, RRF to fuse them*
- "Evaluation?" — *Claude as judge, three metrics*

Each decision happened in the moment. The model executed well. By end of day, I had a clean system:

```
claudecode/
├── src/
│   ├── ingestion/      # PDF, DOCX, MD, HTML, CSV, JSON, TXT
│   ├── retrieval/      # ChromaDB + BM25 + RRF
│   ├── generation/     # RAGChain with streaming + citations
│   ├── evaluation/     # Claude-as-judge metrics
│   └── improvement/    # Log analysis + chunk A/B testing
├── ingest.py           # CLI: index documents
├── chat.py             # CLI: interactive streaming chat
├── evaluate.py         # CLI: run benchmark
├── api.py              # FastAPI REST + SSE streaming
└── improve.py          # CLI: analyze and tune
```

**1,845 lines of source code. All tests green on day one.**

The interactive session produced clean, layered, well-structured code. Because I was watching at every step, nothing was left loose. I'd call this the highest-discipline path.

What it didn't produce: auto-tuning beyond chunk size A/B testing, a web UI, offline operation, or a comprehensive evaluation suite. Those weren't bad decisions — they just weren't decisions I made, because no one prompted me to make them.

---

## Run 2: Claude Code + Neo-MCP

I wrote the same brief, dispatched it through Neo-MCP, and closed my laptop.

About two hours later, I had a codebase waiting for me. **3,900 lines of source code.** A 15-section implementation report. And a system that had made a series of architectural decisions I hadn't asked for and — when I looked at the code — were largely the right calls.

```
neomcp/
├── vector_store.py     # ChromaDB + BM25 + RRF (explicit rank maps)
├── retrieval.py        # 5-step pipeline with always-on reranking
├── generation.py       # Qwen2.5-0.5B — fully local, zero API cost
├── evaluation.py       # P@K, R@K, MRR, NDCG + RAGAS framework
├── auto_tune.py        # Grid search, 5 parameters, 162 configurations
├── app.py              # Gradio web UI
├── cli.py              # Full command suite
├── main.py             # Unified entry point
└── eval_queries.json   # Built-in evaluation set (shipped with the code)
```

I want to be specific about what "the model made autonomous decisions" means here. This isn't marketing. I looked at the actual code. Here are five concrete places where working uninterrupted changed what got built.

---

## Where the Architecture Diverged

### 1. The Retrieval Pipeline Is More Complete

Both builds independently chose hybrid BM25 + dense retrieval with RRF fusion. Neither was told to. That convergence is actually interesting on its own — both models knew this was the right default for general-purpose RAG without being told.

But *inside* the pipeline, the steps are different:

![Pipeline Comparison](assets/pipeline-comparison.svg)

The key difference isn't the step count — it's the *default for reranking*.

The interactive build makes reranking opt-in. You have to pass `--rerank` explicitly. The autonomous build makes it always-on. That's a judgment call about what a production RAG system should do. The autonomous model made the correct one.

**Interactive (`claudecode/src/retrieval/retriever.py`):**
```python
def retrieve(self, query: str, top_k: int = None, rerank: bool = False):
    dense  = self._vector_store.query(query, n=fetch_k)
    sparse = self._bm25.search(query, n=fetch_k)
    fused  = _rrf_fuse([dense, sparse], [0.7, 0.3])

    if rerank and len(fused) > 1:   # skipped unless caller passes rerank=True
        fused = self._rerank(fused, query)

    return fused[:top_k]
```

**Autonomous (`neomcp/retrieval.py`):**
```python
def retrieve(self, query: str, top_k: int = None, ...):
    queries = self.expand_query(query)           # 3 variants
    if use_hyde:
        queries[0] = self.hyde_generate(query)   # embed hypothetical answer

    all_results = []
    for q in queries:
        all_results.extend(self.vector_store.hybrid_search(q, top_k=fetch_k))

    # Deduplicate by content hash
    seen, deduped = set(), []
    for r in all_results:
        if r["text"][:200] not in seen:
            seen.add(r["text"][:200]); deduped.append(r)

    # Cross-encoder reranking — always runs
    if self.config.get("use_reranking", True):
        deduped = self._rerank_results(deduped[:self.rerank_top_k], query)

    return deduped[:top_k]
```

Cross-encoder reranking consistently improves retrieval precision. When no one was asking "should I include this?", the answer was always yes.

---

### 2. Auto-Tuning Covers the Actual Parameter Space

![Auto-tuning Comparison](assets/autotuning-comparison.svg)

The interactive build has auto-tuning. Here's what it does:

```python
# claudecode/src/improvement/optimizer.py
def tune_chunk_sizes(self, sizes=[256, 512, 768, 1024, 1536]):
    # For each size: re-chunk → embed → sample 10 queries
    # Score = average top-1 cosine similarity
    # Return best_size
```

One parameter. Cosine similarity as a proxy metric. Useful, but limited.

The autonomous build:

```python
# neomcp/auto_tune.py
GRID_SEARCH_PARAMS = {
    "chunk_size":    [256, 512, 1024],    # 3
    "overlap":       [0, 64, 128],         # 3
    "top_k":         [3, 5, 10],           # 3
    "hybrid_weight": [0.3, 0.5, 0.7],     # 3  ← BM25/dense balance
    "rerank_top_k":  [10, 20],             # 2
}
# 162 configurations
# Composite score = 0.4·recall + 0.3·faithfulness + 0.3·answer_relevancy
# Best config → config/best_config.json (system loads this automatically)
```

162 configurations across five parameters with a real composite metric. After a tune run, the system loads the best config automatically. No manual intervention needed.

I didn't ask for this. The autonomous model built it because it's the correct thing to build when your goal is "improve retrieval quality automatically." That was literally in the brief. The interactive session interpreted it as "analyze logs and A/B test chunk sizes." The autonomous session interpreted it as "run a comprehensive grid search and persist the winner."

---

### 3. The Whole System Runs Offline

This one surprised me most.

The interactive build wraps the Anthropic API:

```python
# claudecode/src/generation/chain.py
self._client = anthropic.Anthropic()  # ANTHROPIC_API_KEY required

with self._client.messages.stream(
    model="claude-opus-4-8",
    thinking={"type": "adaptive"},
    ...
) as stream:
    for text in stream.text_stream:
        yield text
```

That's the right call when you're optimizing for answer quality. Claude claude-opus-4-8 with adaptive thinking handles complex multi-step reasoning significantly better.

But the autonomous build chose differently:

```python
# neomcp/generation.py
class LocalLLM:
    def _load(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_name, trust_remote_code=True)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_name, torch_dtype="auto", low_cpu_mem_usage=True)
```

Qwen2.5-0.5B-Instruct, lazy-loaded, runs on CPU, no network calls at inference time. The `.env.example` requires zero API keys.

When I looked at the code to understand why, I think the answer is: the autonomous build had no assumption that the user has an Anthropic API key. An interactive session happens in a developer's environment where the key is already set. An autonomous build for a *general-purpose* system considers the full range of deployment targets — enterprise data residency requirements, on-prem clusters, air-gapped environments. So it defaulted to the option that works everywhere.

The tradeoff is answer quality. For complex reasoning over rich documents, Claude claude-opus-4-8 is significantly better. But for the brief as written, local-first is the more defensible default.

---

### 4. The Evaluation Suite Is Broader and Ships Ready to Use

The interactive build produces a clean LLM-as-judge evaluator:

```python
# claudecode/src/evaluation/metrics.py
class RAGEvaluator:
    def evaluate_all(self, question, answer, context):
        faithfulness     = self._call_claude(_FAITHFULNESS_PROMPT, ...)
        answer_relevance = self._call_claude(_ANSWER_RELEVANCE_PROMPT, ...)
        context_recall   = self._call_claude(_CONTEXT_RECALL_PROMPT, ...)
        return {"average": (f + ar + cr) / 3}
```

Three metrics, deep qualitative signal. Good for understanding *why* answers are wrong, not just *that* they're wrong.

The autonomous build:

```python
# neomcp/evaluation.py
def compute_retrieval_metrics(retrieved, ground_truth, k):
    return {
        "precision_at_k": ...,   # fraction of retrieved that are relevant
        "recall_at_k":    ...,   # fraction of relevant that were retrieved
        "mrr":            ...,   # Mean Reciprocal Rank
        "ndcg":           ...,   # Normalized Discounted Cumulative Gain
    }

# Then RAGAS on top (if installed):
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
result = evaluate(dataset, metrics=[faithfulness, answer_relevancy, ...])
```

Eight metrics. Four deterministic retrieval metrics (no API cost, CI-safe), four RAGAS generation metrics optionally. And the repo *ships* with `eval_queries.json` populated. You can run `python main.py evaluate` on a fresh clone and get real numbers immediately.

The interactive build generates test cases on the fly (which works). The autonomous build treated the evaluation set as a first-class deliverable, not an afterthought.

---

### 5. The Gradio UI Appeared Without Being Asked

Nowhere in the brief does it say "build a web UI."

```python
# neomcp/app.py — exists, full Gradio interface
python main.py webui  # → http://localhost:7860
```

The interactive session didn't build a UI because I didn't think to ask for one. The autonomous session built one because it's the obvious completion of "build a chatbot." A chatbot without a UI is a library. With a UI it's a product.

This is the thing that's hardest to explain to someone who hasn't run both approaches. The interactive session is highly responsive to explicit instructions. The autonomous session is responsive to *intent*. "Build a RAG chatbot" has implicit requirements that never get articulated in a back-and-forth. The autonomous build fulfilled more of them.

---

## The Part That Could Be Misleading

I want to be honest about something before you run with the "autonomous is better" conclusion, because it's more nuanced than that.

The autonomous build required a wiring pass. Not a long one — 30-60 minutes — but it was real work. An unattended build doesn't have a human verifying each piece as it's written, so there were loose ends to tie up at delivery.

The interactive build had no loose ends. Every module was verified when it was written. Tests were green on day one with no follow-up.

The correct comparison:

| | Interactive | Autonomous |
|---|---|---|
| **Discipline** | High (human checks every piece) | Medium (needs wiring pass) |
| **Feature scope** | Focused | Wide |
| **Production defaults** | Conservative | Ambitious |
| **Verified on delivery** | Yes | After ~30-60 min pass |
| **Code structure** | Layered `src/` (maintainable) | Flat modules (readable) |

Neither is universally better. The interactive session is better when you know exactly what you want and need it working right now. The autonomous session is better when you want the model to make good architectural decisions on your behalf and you're willing to spend 30 minutes verifying the result.

For most non-trivial systems, the autonomous path delivers a more complete product in less total human time — even accounting for the wiring pass. But "more complete" and "working immediately" are different things, and both matter.

---

## What I Actually Learned

The headline finding — autonomous build, more features, better defaults — is real but it's not the interesting part.

The interesting part is *why* the autonomous build went further.

When you're in an interactive session, every architectural decision has a cost: it takes time to surface the question, discuss it, and get an answer. So you naturally skip the ones that feel optional. "Should I include auto-tuning?" probably doesn't come up. "Should I build a web UI?" probably doesn't come up. The system you build is shaped by which decisions you thought to make explicit.

When the model works autonomously, there's no such filtering. It works through the full problem space. "Should I include auto-tuning?" — yes, because the brief says "improve retrieval quality automatically" and grid search is the right way to do that. "Should I build a web UI?" — yes, because a chatbot has a natural UI surface. These aren't novel decisions; they're *obvious* ones that got skipped in the interactive build because no one asked.

The real leverage of autonomous operation isn't speed. It's **coverage**. The model considers more of the decision space because no one is filtering the decisions down to the ones worth interrupting the human for.

---

## When to Use Which

**Use interactive Claude Code when:**
- You have strong opinions about the architecture and want them respected
- The task needs to be working on delivery with no follow-up
- You're in exploration mode and learning from the process
- The scope is tight and you don't want the model going further

**Use Neo-MCP when:**
- You want the model's best judgment on architecture, not just execution
- You can tolerate a short verification pass after delivery
- The brief has implicit requirements you haven't fully articulated
- You're building something production-ready, not a prototype

**The pipeline for serious work:**

1. Write a spec with intent, not exhaustive detail
2. Dispatch via Neo-MCP, go do something else
3. 30-60 minute verification pass when it comes back
4. Ship

That's what this project became. Neo built the scaffold with production defaults; the verification pass proved it. The combined result was broader than the interactive build and faster to ship than doing it entirely interactively.

---

## Try It Yourself

Both codebases are in this repo. The brief was identical. The code is the evidence.

```bash
# Offline, no API key needed
cd neomcp && bash run.sh
python main.py chat

# API-backed, streaming, REST
cd claudecode
export ANTHROPIC_API_KEY=sk-ant-...
python ingest.py documents/ && python chat.py
```

Read `neomcp/retrieval.py` and `claudecode/src/retrieval/retriever.py` back to back. The difference in pipeline depth is visible in the source.

I'm genuinely curious whether other people see the same pattern. Are there tasks where the interactive session goes *further* than the autonomous one? I think there probably are — highly exploratory work, subtle requirements that only surface through dialogue. But for "build a production-grade system from a spec" — which is most of what AI engineers actually do — the autonomous path covers more ground than I expected.

---

*Gaurav Vij · [heyneo.so](https://heyneo.so) · June 2026*

*Full source: [`task2/neomcp/`](neomcp/) (autonomous) and [`task2/claudecode/`](claudecode/) (interactive)*
