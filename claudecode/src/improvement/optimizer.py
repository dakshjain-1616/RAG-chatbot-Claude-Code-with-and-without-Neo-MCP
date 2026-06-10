"""Auto-improvement: analyze retrieval logs, tune parameters, generate test cases."""
from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path

import anthropic


class RetrievalOptimizer:
    """Analyzes retrieval logs and suggests improvements."""

    def __init__(self, log_path: str, model: str = "claude-opus-4-8"):
        self.log_path = log_path
        self._client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
        self._model = model

    def load_logs(self) -> list[dict]:
        if not Path(self.log_path).exists():
            return []
        with open(self.log_path) as f:
            return [json.loads(line) for line in f if line.strip()]

    def analyze_patterns(self) -> dict:
        logs = self.load_logs()
        if not logs:
            return {"total_queries": 0}

        source_hits: Counter = Counter()
        top_scores: list[float] = []
        low_coverage_queries: list[str] = []

        for entry in logs:
            hits = entry.get("hits", [])
            for h in hits:
                source_hits[h["source"]] += 1
            if hits:
                top_scores.append(hits[0]["score"])
            if not hits or hits[0]["score"] < 0.1:
                low_coverage_queries.append(entry.get("query", ""))

        avg_top_score = sum(top_scores) / len(top_scores) if top_scores else 0.0
        return {
            "total_queries": len(logs),
            "avg_top_score": round(avg_top_score, 4),
            "top_sources": source_hits.most_common(5),
            "low_coverage_queries": low_coverage_queries[:10],
        }

    def suggest_improvements(self, analysis: dict) -> list[str]:
        if analysis["total_queries"] == 0:
            return ["No queries logged yet. Run some queries first."]

        prompt = f"""You are a RAG system expert. Analyze these retrieval statistics and suggest concrete improvements.

Statistics:
{json.dumps(analysis, indent=2)}

Provide 3–5 specific, actionable recommendations to improve retrieval quality.
Consider: chunk size, overlap, hybrid weights, query rewriting, HyDE, multi-query retrieval.
Return as a JSON array of recommendation strings."""

        resp = self._client.messages.create(
            model=self._model,
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}],
        )
        text = resp.content[0].text.strip()
        start = text.find("[")
        end = text.rfind("]") + 1
        if start >= 0 and end > start:
            return json.loads(text[start:end])
        return [text]

    def generate_test_cases(self, chunks: list[dict], n: int = 10) -> list[dict]:
        """Generate synthetic QA pairs from document chunks for benchmarking."""
        import random
        sample = random.sample(chunks, min(n * 2, len(chunks)))

        combined = "\n\n".join(
            f"[Chunk from {Path(c.get('source','?')).name}]\n{c['text']}"
            for c in sample[:8]
        )

        prompt = f"""Generate {n} question-answer pairs from these document excerpts.
Each pair should test factual retrieval. Vary difficulty.

Documents:
{combined}

Return JSON array: [{{"question": "...", "reference": "..."}}]"""

        resp = self._client.messages.create(
            model=self._model,
            max_tokens=2048,
            messages=[{"role": "user", "content": prompt}],
        )
        text = resp.content[0].text.strip()
        start = text.find("[")
        end = text.rfind("]") + 1
        if start >= 0 and end > start:
            return json.loads(text[start:end])
        return []

    def tune_chunk_size(
        self,
        documents,
        chain_factory,
        test_cases: list[dict],
        evaluator,
        chunk_sizes: list[int] | None = None,
    ) -> dict:
        """A/B test different chunk sizes and return the best performer."""
        from src.ingestion.chunker import chunk_documents
        from src.retrieval.bm25 import BM25Index
        from src.retrieval.embedder import Embedder
        from src.retrieval.retriever import HybridRetriever
        from src.retrieval.store import VectorStore

        sizes = chunk_sizes or [256, 512, 1024]
        results = {}

        embedder = Embedder()
        for size in sizes:
            chunks = chunk_documents(documents, chunk_size=size, chunk_overlap=size // 8)
            chain = chain_factory(chunks, embedder)
            bench = evaluator.run_benchmark(test_cases[:5], chain)
            results[size] = bench["averages"]
            print(f"  chunk_size={size}: {bench['averages']}")

        best_size = max(results, key=lambda s: results[s].get("faithfulness", 0))
        return {"results": results, "best_chunk_size": best_size}
