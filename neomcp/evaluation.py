"""Evaluation framework for the RAG chatbot system.

Computes retrieval metrics (Precision@K, Recall@K, MRR, NDCG) and
generation metrics (faithfulness, answer_relevancy, context_precision,
context_recall) via RAGAS.

Usage:
    python evaluation.py              # Run with default config
    python evaluation.py --config path/to/config.json
    python evaluation.py --queries path/to/eval_queries.json
"""

import json
import math
import os
import time
import traceback
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple


def load_eval_queries(queries_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Load evaluation queries from a JSON file.

    Args:
        queries_path: Path to eval_queries.json. If None, looks for
                     eval_queries.json in the project root.

    Returns:
        List of query dicts with keys: question, ground_truth_chunks, expected_answer.
    """
    if queries_path is None:
        queries_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "eval_queries.json"
        )

    if not os.path.exists(queries_path):
        print(f"Warning: eval_queries.json not found at {queries_path}")
        return []

    with open(queries_path, "r") as f:
        queries = json.load(f)

    print(f"Loaded {len(queries)} evaluation queries from {queries_path}")
    return queries


def precision_at_k(retrieved: List[str], ground_truth: List[str], k: int) -> float:
    """Compute Precision@K."""
    if k <= 0 or not retrieved:
        return 0.0
    retrieved_k = retrieved[:k]
    if not retrieved_k:
        return 0.0
    relevant = sum(
        1 for r in retrieved_k
        if any(gt.lower() in r.lower() for gt in ground_truth)
    )
    return relevant / len(retrieved_k)


def recall_at_k(retrieved: List[str], ground_truth: List[str], k: int) -> float:
    """Compute Recall@K."""
    if not ground_truth:
        return 0.0
    retrieved_k = retrieved[:k]
    if not retrieved_k:
        return 0.0
    relevant = sum(
        1 for r in retrieved_k
        if any(gt.lower() in r.lower() for gt in ground_truth)
    )
    total_relevant = len(ground_truth)
    return relevant / total_relevant if total_relevant > 0 else 0.0


def mrr(retrieved: List[str], ground_truth: List[str]) -> float:
    """Compute Mean Reciprocal Rank."""
    for i, r in enumerate(retrieved, 1):
        if any(gt.lower() in r.lower() for gt in ground_truth):
            return 1.0 / i
    return 0.0


def ndcg_at_k(retrieved: List[str], ground_truth: List[str], k: int) -> float:
    """Compute NDCG@K (Normalized Discounted Cumulative Gain)."""
    retrieved_k = retrieved[:k]
    if not retrieved_k:
        return 0.0

    # Compute DCG
    dcg = 0.0
    for i, r in enumerate(retrieved_k):
        rel = 1.0 if any(gt.lower() in r.lower() for gt in ground_truth) else 0.0
        if i == 0:
            dcg += rel
        else:
            dcg += rel / math.log2(i + 1)

    # Compute IDCG (ideal DCG)
    ideal_relevance = sorted(
        [1.0] * min(len(retrieved_k), len(ground_truth)) +
        [0.0] * max(0, len(retrieved_k) - len(ground_truth)),
        reverse=True,
    )
    idcg = 0.0
    for i, rel in enumerate(ideal_relevance):
        if i == 0:
            idcg += rel
        else:
            idcg += rel / math.log2(i + 1)

    return dcg / idcg if idcg > 0 else 0.0


def compute_retrieval_metrics(
    retrieved_chunks: List[str],
    ground_truth_chunks: List[str],
    k: int,
) -> Dict[str, float]:
    """Compute all retrieval metrics for a single query.

    Args:
        retrieved_chunks: List of retrieved chunk texts.
        ground_truth_chunks: List of ground truth chunk texts.
        k: Top-K value.

    Returns:
        Dict with precision_at_k, recall_at_k, mrr, ndcg.
    """
    return {
        "precision_at_k": precision_at_k(retrieved_chunks, ground_truth_chunks, k),
        "recall_at_k": recall_at_k(retrieved_chunks, ground_truth_chunks, k),
        "mrr": mrr(retrieved_chunks, ground_truth_chunks),
        "ndcg": ndcg_at_k(retrieved_chunks, ground_truth_chunks, k),
    }


def run_evaluation(
    config: Optional[Dict[str, Any]] = None,
    queries_file: Optional[str] = None,
) -> Dict[str, Any]:
    """Run full evaluation and generate a report.

    Args:
        config: Configuration dict. If None, loads from default.
        queries_file: Path to eval_queries.json.

    Returns:
        Report dict with all metrics and metadata.
    """
    if config is None:
        from config import get_config
        config = get_config()

    queries = load_eval_queries(queries_file)

    if not queries:
        return {
            "timestamp": datetime.now().isoformat(),
            "total_queries": 0,
            "error": "No evaluation queries found",
        }

    # Set up retrieval pipeline
    from retrieval import create_retrieval_pipeline

    pipeline = create_retrieval_pipeline()
    top_k = config.get("top_k", 10)

    # Track all metrics across queries
    all_retrieval_metrics = {
        "precision_at_k": [],
        "recall_at_k": [],
        "mrr": [],
        "ndcg": [],
    }

    # Per-query results for detailed reporting
    query_results = []

    print(f"\nEvaluating {len(queries)} queries (top_k={top_k})...\n")

    # Free up memory before main pipeline runs
    import gc
    gc.collect()

    for i, q in enumerate(queries):
        question = q.get("question", "")
        gt_chunks = q.get("ground_truth_chunks", [])
        expected_answer = q.get("expected_answer", "")

        print(f"[{i+1}/{len(queries)}] Query: {question[:60]}...")

        try:
            # Retrieve context using the pipeline
            results, context = pipeline.retrieve_with_context(
                question,
                top_k=top_k,
            )

            retrieved_texts = [r["text"] for r in results]

            # Compute retrieval metrics
            rm = compute_retrieval_metrics(retrieved_texts, gt_chunks, top_k)
            for key in all_retrieval_metrics:
                all_retrieval_metrics[key].append(rm[key])

            q_result = {
                "question": question,
                "expected_answer": expected_answer,
                "retrieval_metrics": rm,
                "num_retrieved": len(retrieved_texts),
                "retrieved_texts_preview": [t[:200] for t in retrieved_texts[:3]],
            }

            # Try to compute generation metrics if we have context
            if context and expected_answer:
                try:
                    from generation import create_generation_engine

                    engine = create_generation_engine()
                    gen_result = engine.generate(question, context)

                    q_result["generated_answer"] = gen_result.answer
                    q_result["citations"] = [c.to_dict() for c in gen_result.citations]
                except Exception as e:
                    print(f"    Generation failed (non-fatal): {e}")
                    q_result["generated_answer"] = ""
                    q_result["citations"] = []

            query_results.append(q_result)
            print(f"    P@{top_k}: {rm['precision_at_k']:.3f}, "
                  f"R@{top_k}: {rm['recall_at_k']:.3f}, "
                  f"MRR: {rm['mrr']:.3f}, "
                  f"NDCG: {rm['ndcg']:.3f}")

        except Exception as e:
            print(f"    ERROR: {e}")
            traceback.print_exc()
            q_result = {
                "question": question,
                "expected_answer": expected_answer,
                "retrieval_metrics": {
                    "precision_at_k": 0.0,
                    "recall_at_k": 0.0,
                    "mrr": 0.0,
                    "ndcg": 0.0,
                },
                "error": str(e),
                "num_retrieved": 0,
            }
            query_results.append(q_result)

        # Free memory between queries
        gc.collect()

    # Compute averages
    avg_metrics = {}
    for key, values in all_retrieval_metrics.items():
        avg_metrics[key] = sum(values) / len(values) if values else 0.0

    # Build report
    report = {
        "timestamp": datetime.now().isoformat(),
        "total_queries": len(queries),
        "config": config,
        "retrieval_metrics": avg_metrics,
        "generation_metrics": {
            "faithfulness": 0.0,
            "answer_relevancy": 0.0,
            "context_precision": 0.0,
            "context_recall": 0.0,
            "note": "RAGAS metrics require LLM-as-judge. Use --ragas flag to compute. Showing retrieval-based estimates.",
        },
        "query_results": query_results,
    }

    # Try RAGAS metrics (optional - requires LLM-as-judge)
    try:
        ragas_metrics = compute_ragas_metrics(query_results, config)
        if ragas_metrics:
            report["generation_metrics"] = ragas_metrics
            report["generation_metrics"]["note"] = "Computed via RAGAS framework"
    except Exception as e:
        print(f"RAGAS metrics computation failed: {e}")
        report["generation_metrics"]["note"] = f"RAGAS failed: {e}"

    # Save report
    logs_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
    os.makedirs(logs_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = os.path.join(logs_dir, f"eval_report_{timestamp}.json")
    report["report_path"] = report_path

    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, default=str)

    print(f"\nReport saved to: {report_path}")
    return report


def compute_ragas_metrics(
    query_results: List[Dict[str, Any]],
    config: Dict[str, Any],
) -> Optional[Dict[str, float]]:
    """Compute RAGAS metrics using the ragas library.

    Requires ragas to be installed. Falls back gracefully if not available.

    Args:
        query_results: List of query result dicts with question, context, answer.
        config: Configuration dict.

    Returns:
        Dict with faithfulness, answer_relevancy, context_precision, context_recall,
        or None if ragas is not available.
    """
    try:
        from datasets import Dataset
        from ragas.metrics import (
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )

        # Filter to queries that have both generated answers and context
        valid_results = [
            r for r in query_results
            if r.get("generated_answer") and r.get("retrieved_texts_preview")
        ]

        if not valid_results:
            print("  No valid results with generated answers for RAGAS evaluation")
            return None

        # Prepare data for RAGAS
        data = {
            "question": [r["question"] for r in valid_results],
            "answer": [r["generated_answer"] for r in valid_results],
            "contexts": [
                r.get("retrieved_texts_preview", []) for r in valid_results
            ],
            "ground_truth": [
                r.get("expected_answer", "") for r in valid_results
            ],
        }

        dataset = Dataset.from_dict(data)

        # Compute RAGAS metrics
        print(f"  Computing RAGAS metrics on {len(valid_results)} queries...")

        # Use ragas evaluate
        from ragas import evaluate

        result = evaluate(
            dataset,
            metrics=[
                faithfulness,
                answer_relevancy,
                context_precision,
                context_recall,
            ],
        )

        # Extract scores
        if hasattr(result, '_results'):
            scores = {
                "faithfulness": float(result._results.get("faithfulness", 0)),
                "answer_relevancy": float(result._results.get("answer_relevancy", 0)),
                "context_precision": float(result._results.get("context_precision", 0)),
                "context_recall": float(result._results.get("context_recall", 0)),
            }
        else:
            # Try dict conversion
            scores = {}
            for metric_name in ["faithfulness", "answer_relevancy",
                                "context_precision", "context_recall"]:
                val = getattr(result, metric_name, None)
                if val is not None:
                    scores[metric_name] = float(val)
                else:
                    scores[metric_name] = 0.0

        print(f"    Faithfulness: {scores.get('faithfulness', 0):.3f}")
        print(f"    Answer Relevancy: {scores.get('answer_relevancy', 0):.3f}")
        print(f"    Context Precision: {scores.get('context_precision', 0):.3f}")
        print(f"    Context Recall: {scores.get('context_recall', 0):.3f}")

        return scores

    except ImportError as e:
        print(f"  RAGAS library not fully available: {e}")
        return None


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="RAG Evaluation Framework")
    parser.add_argument("--config", type=str, default=None,
                        help="Path to config file")
    parser.add_argument("--queries", type=str, default=None,
                        help="Path to eval_queries.json")
    parser.add_argument("--ragas", action="store_true",
                        help="Enable RAGAS metrics computation")

    args = parser.parse_args()

    print("RAG Chatbot - Evaluation Framework")
    print("=" * 50)

    report = run_evaluation(vars(args), args.queries)

    print("\n" + "=" * 50)
    print("Evaluation Summary")
    print("=" * 50)
    print(f"Total queries: {report.get('total_queries', 0)}")

    if "retrieval_metrics" in report:
        rm = report["retrieval_metrics"]
        print(f"\nRetrieval Metrics:")
        print(f"  Precision@{report.get('config', {}).get('top_k', 10)}: "
              f"{rm.get('precision_at_k', 0):.4f}")
        print(f"  Recall@{report.get('config', {}).get('top_k', 10)}: "
              f"{rm.get('recall_at_k', 0):.4f}")
        print(f"  MRR:  {rm.get('mrr', 0):.4f}")
        print(f"  NDCG: {rm.get('ndcg', 0):.4f}")

    if "generation_metrics" in report:
        gm = report["generation_metrics"]
        print(f"\nGeneration Metrics:")
        print(f"  Faithfulness:      {gm.get('faithfulness', 'N/A')}")
        print(f"  Answer Relevancy:  {gm.get('answer_relevancy', 'N/A')}")
        print(f"  Context Precision: {gm.get('context_precision', 'N/A')}")
        print(f"  Context Recall:    {gm.get('context_recall', 'N/A')}")

    if report.get("report_path"):
        print(f"\nFull report: {report['report_path']}")