"""RAG evaluation metrics: faithfulness, answer relevance, context recall."""
from __future__ import annotations

import json
import os
from typing import TYPE_CHECKING

import anthropic

if TYPE_CHECKING:
    pass

_FAITHFULNESS_PROMPT = """\
You are evaluating whether an AI answer is faithful to its source context.

Context:
{context}

Answer:
{answer}

Evaluate faithfulness on a scale of 0.0–1.0:
- 1.0: Every claim in the answer is directly supported by the context.
- 0.5: Most claims supported, minor additions.
- 0.0: Answer contains significant unsupported or contradictory claims.

Also list any unsupported statements.

Respond with JSON:
{{"score": <float>, "unsupported": [<statement>, ...]}}
"""

_ANSWER_RELEVANCE_PROMPT = """\
Question: {question}

Answer: {answer}

Rate how directly and completely this answer addresses the question (0.0–1.0):
- 1.0: Directly and completely answers the question.
- 0.5: Partially answers or is somewhat off-topic.
- 0.0: Does not address the question.

Respond with JSON:
{{"score": <float>, "reason": "<one-line explanation>"}}
"""

_CONTEXT_RECALL_PROMPT = """\
Question: {question}

Retrieved Chunks:
{chunks}

Reference Answer (ground truth): {reference}

What fraction of the information needed to answer the question is present in the retrieved chunks? (0.0–1.0)

Respond with JSON:
{{"score": <float>, "missing": "<what key information is missing, if any>"}}
"""


def _call_claude(client: anthropic.Anthropic, prompt: str, model: str) -> dict:
    resp = client.messages.create(
        model=model,
        max_tokens=512,
        messages=[{"role": "user", "content": prompt}],
    )
    text = resp.content[0].text.strip()
    # Extract JSON from response
    start = text.find("{")
    end = text.rfind("}") + 1
    if start >= 0 and end > start:
        return json.loads(text[start:end])
    return {"score": 0.0, "error": text}


class RAGEvaluator:
    def __init__(self, model: str = "claude-opus-4-8"):
        self._client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
        self._model = model

    def evaluate_faithfulness(self, answer: str, context_chunks: list[dict]) -> dict:
        context = "\n\n".join(f"[{i+1}] {h['text']}" for i, h in enumerate(context_chunks))
        prompt = _FAITHFULNESS_PROMPT.format(context=context, answer=answer)
        result = _call_claude(self._client, prompt, self._model)
        return {"metric": "faithfulness", **result}

    def evaluate_answer_relevance(self, question: str, answer: str) -> dict:
        prompt = _ANSWER_RELEVANCE_PROMPT.format(question=question, answer=answer)
        result = _call_claude(self._client, prompt, self._model)
        return {"metric": "answer_relevance", **result}

    def evaluate_context_recall(
        self, question: str, context_chunks: list[dict], reference: str
    ) -> dict:
        chunks_text = "\n\n".join(f"[{i+1}] {h['text']}" for i, h in enumerate(context_chunks))
        prompt = _CONTEXT_RECALL_PROMPT.format(
            question=question, chunks=chunks_text, reference=reference
        )
        result = _call_claude(self._client, prompt, self._model)
        return {"metric": "context_recall", **result}

    def evaluate_all(
        self,
        question: str,
        answer: str,
        context_chunks: list[dict],
        reference: str | None = None,
    ) -> dict:
        results = {}
        results["faithfulness"] = self.evaluate_faithfulness(answer, context_chunks)
        results["answer_relevance"] = self.evaluate_answer_relevance(question, answer)
        if reference:
            results["context_recall"] = self.evaluate_context_recall(
                question, context_chunks, reference
            )
        scores = [v.get("score", 0.0) for v in results.values()]
        results["overall_score"] = sum(scores) / len(scores) if scores else 0.0
        return results

    def run_benchmark(self, test_cases: list[dict], chain) -> dict:
        """
        Run evaluation on a list of test cases.
        Each test case: {"question": str, "reference": str (optional)}
        """
        all_results = []
        for tc in test_cases:
            resp = chain.invoke(tc["question"])
            eval_result = self.evaluate_all(
                question=tc["question"],
                answer=resp["answer"],
                context_chunks=resp["context_chunks"],
                reference=tc.get("reference"),
            )
            all_results.append({
                "question": tc["question"],
                "answer": resp["answer"],
                "evaluation": eval_result,
            })

        avg = {}
        for metric in ["faithfulness", "answer_relevance", "context_recall"]:
            scores = [
                r["evaluation"].get(metric, {}).get("score", 0.0)
                for r in all_results
                if metric in r["evaluation"]
            ]
            if scores:
                avg[metric] = sum(scores) / len(scores)

        return {"results": all_results, "averages": avg}
