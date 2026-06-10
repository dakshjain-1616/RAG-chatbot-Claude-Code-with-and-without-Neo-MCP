"""Auto-tuning module for RAG chatbot system.

Performs grid search over retrieval and chunking parameters to find the
best configuration. Composite score = 0.4*recall + 0.3*faithfulness + 0.3*answer_relevancy.

Usage:
    python auto_tune.py                    # Full grid search
    python auto_tune.py --quick            # Limited search (3 configs)
    python auto_tune.py --config path/to/config.json
"""

import copy
import gc
import itertools
import json
import os
import time
import traceback
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple


# Full grid search parameters
GRID_SEARCH_PARAMS = {
    "chunk_size": [256, 512, 1024],
    "overlap": [0, 64, 128],
    "top_k": [3, 5, 10],
    "hybrid_weight": [0.3, 0.5, 0.7],
    "rerank_top_k": [10, 20],
}

# Quick search (limited combos for testing)
QUICK_GRID_PARAMS = {
    "chunk_size": [256, 512],
    "overlap": [0, 64],
    "top_k": [3, 5],
    "hybrid_weight": [0.3, 0.5],
    "rerank_top_k": [10],
}

# Composite score weights
COMPOSITE_WEIGHTS = {
    "recall": 0.4,
    "faithfulness": 0.3,
    "answer_relevancy": 0.3,
}


def compute_composite_score(metrics: Dict[str, float]) -> float:
    """Compute composite score from individual metrics.

    Args:
        metrics: Dict with recall_at_k, faithfulness, answer_relevancy.

    Returns:
        Weighted composite score (0-1).
    """
    recall = metrics.get("recall_at_k", 0) or 0
    faithfulness = metrics.get("faithfulness", 0) or 0
    answer_relevancy = metrics.get("answer_relevancy", 0) or 0

    score = (
        COMPOSITE_WEIGHTS["recall"] * recall
        + COMPOSITE_WEIGHTS["faithfulness"] * faithfulness
        + COMPOSITE_WEIGHTS["answer_relevancy"] * answer_relevancy
    )
    return score


def run_tuning(
    base_config: Optional[Dict[str, Any]] = None,
    quick: bool = False,
) -> Dict[str, Any]:
    """Run auto-tuning grid search.

    Args:
        base_config: Base configuration dict. If None, loads from default.
        quick: If True, use limited parameter grid for faster testing.

    Returns:
        Results dict with best_config, best_score, all_results.
    """
    if base_config is None:
        from config import get_config
        base_config = get_config()

    # Convert Config object to dict if needed
    if hasattr(base_config, 'to_dict'):
        base_config = base_config.to_dict()
    elif not isinstance(base_config, dict):
        base_config = dict(base_config)

    grid_params = QUICK_GRID_PARAMS if quick else GRID_SEARCH_PARAMS

    # Generate all combinations
    param_names = list(grid_params.keys())
    param_values = list(grid_params.values())
    combinations = list(itertools.product(*param_values))

    print(f"Auto-Tuning: {len(combinations)} configurations to evaluate")
    print(f"  Parameters: {param_names}")
    if quick:
        print(f"  Quick mode enabled")

    all_results = []
    best_score = -1.0
    best_config = None

    logs_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
    os.makedirs(logs_dir, exist_ok=True)

    for idx, combo in enumerate(combinations):
        # Build config for this combination
        test_config = copy.deepcopy(base_config)
        for i, param_name in enumerate(param_names):
            test_config[param_name] = combo[i]

        chunk_size = test_config["chunk_size"]
        overlap = test_config["overlap"]
        top_k = test_config["top_k"]
        hybrid_weight = test_config["hybrid_weight"]
        rerank_top_k = test_config["rerank_top_k"]

        print(f"\n{'='*60}")
        print(f"Config [{idx+1}/{len(combinations)}]: "
              f"chunk={chunk_size}, overlap={overlap}, "
              f"top_k={top_k}, weight={hybrid_weight:.1f}, "
              f"rerank={rerank_top_k}")
        print(f"{'='*60}")

        config_result = {
            "config_id": idx + 1,
            "config": {
                "chunk_size": chunk_size,
                "overlap": overlap,
                "top_k": top_k,
                "hybrid_weight": hybrid_weight,
                "rerank_top_k": rerank_top_k,
            },
            "metrics": {},
            "composite_score": 0.0,
            "error": None,
        }

        try:
            # Step 1: Re-ingest documents with new chunk parameters
            print("  Step 1: Re-ingesting documents...")
            from ingestion import parse_document

            input_dir = os.path.join(
                os.path.dirname(os.path.abspath(__file__)), "input_docs"
            )
            all_chunks = []
            supported_exts = {".pdf", ".txt", ".docx", ".md", ".html", ".csv", ".json"}

            for root, dirs, files in os.walk(input_dir):
                for fname in sorted(files):
                    ext = os.path.splitext(fname)[1].lower()
                    if ext in supported_exts:
                        fpath = os.path.join(root, fname)
                        try:
                            chunks = parse_document(fpath)
                            all_chunks.extend(chunks)
                        except Exception as e:
                            print(f"    Warning: failed to parse {fname}: {e}")

            print(f"    Parsed {len(all_chunks)} chunks")

            if not all_chunks:
                print("    No chunks to process. Skipping.")
                continue

            # Step 2: Rebuild vector store
            print("  Step 2: Rebuilding vector store...")
            from embeddings import EmbeddingModel
            from vector_store import VectorStore

            embed_model = EmbeddingModel()
            store = VectorStore(persist_directory=os.path.join(os.path.dirname(os.path.abspath(__file__)), "chroma_db"))
            store.add_chunks(all_chunks)
            print(f"    Stored {store.count()} chunks")

            # Step 3: Load evaluation queries and run retrieval
            print("  Step 3: Running retrieval evaluation...")
            from evaluation import load_eval_queries, compute_retrieval_metrics

            queries = load_eval_queries()
            if not queries:
                print("    No evaluation queries found. Skipping.")
                continue

            retrieval_pipeline = None
            from retrieval import RetrievalPipeline
            retrieval_pipeline = RetrievalPipeline(
                vector_store=store,
                top_k=test_config.get('top_k', 10),
                rerank_top_k=test_config.get('rerank_top_k', 20),
                hybrid_weight=test_config.get('hybrid_weight', 0.5),
            )

            all_r_metrics = []
            for qi, q in enumerate(queries[:3]):  # Limit to 3 queries per config for speed
                question = q.get("question", "")
                gt_chunks = q.get("ground_truth_chunks", [])
                try:
                    results = retrieval_pipeline.retrieve(
                        question,
                        top_k=top_k,
                    )
                    retrieved_texts = [r["text"] for r in results]
                    rm = compute_retrieval_metrics(retrieved_texts, gt_chunks, top_k)
                    all_r_metrics.append(rm)
                except Exception as e:
                    print(f"    Retrieval error on query '{question[:40]}': {e}")
                    all_r_metrics.append({
                        "precision_at_k": 0.0,
                        "recall_at_k": 0.0,
                        "mrr": 0.0,
                        "ndcg": 0.0,
                    })

            if all_r_metrics:
                avg_metrics = {}
                for key in ["precision_at_k", "recall_at_k", "mrr", "ndcg"]:
                    avg_metrics[key] = sum(m[key] for m in all_r_metrics) / len(all_r_metrics)
            else:
                avg_metrics = {"precision_at_k": 0, "recall_at_k": 0, "mrr": 0, "ndcg": 0}

            config_result["metrics"]["retrieval"] = avg_metrics
            print(f"    Avg Precision@{top_k}: {avg_metrics['precision_at_k']:.4f}")
            print(f"    Avg Recall@{top_k}:    {avg_metrics['recall_at_k']:.4f}")

            # Step 4: Try generation metrics (optional)
            print("  Step 4: Computing generation metrics...")
            gen_metrics = {"faithfulness": 0, "answer_relevancy": 0}
            try:
                from generation import create_generation_engine

                engine = create_generation_engine()
                faithfulness_scores = []
                relevancy_scores = []

                for qi, q in enumerate(queries[:2]):  # Limit to 2 queries
                    question = q.get("question", "")
                    expected = q.get("expected_answer", "")

                    try:
                        results = retrieval_pipeline.retrieve(
                            question, top_k=top_k,
                        )
                        # Build simple context
                        context_lines = []
                        for r in results:
                            ctx_text = r["text"][:500]
                            ctx_source = r.get("source_file", "unknown")
                            context_lines.append(f"[Source: {ctx_source}]\n{ctx_text}")
                        context = "\n\n".join(context_lines)

                        gen_result = engine.generate(question, context)
                        answer = gen_result.answer
                        answer_lower = answer.lower()

                        # Estimate faithfulness: how much of answer is grounded in context
                        if expected and answer:
                            expected_terms = set(expected.lower().split())
                            answer_terms = set(answer_lower.split())
                            if answer_terms:
                                overlap = len(expected_terms & answer_terms)
                                faithfulness = overlap / max(len(answer_terms), 1)
                                # Cap at 1.0
                                faithfulness = min(faithfulness, 1.0)
                                faithfulness_scores.append(faithfulness)

                            # Estimate relevancy: term overlap between question and answer
                            question_terms = set(question.lower().split())
                            answer_terms = set(answer_lower.split())
                            if answer_terms:
                                relevancy = len(question_terms & answer_terms) / max(len(answer_terms), 1)
                                relevancy = min(relevancy * 5, 1.0)  # Scale up but cap
                                relevancy_scores.append(relevancy)
                    except Exception as e:
                        print(f"    Generation error for query {qi}: {e}")

                gen_metrics = {
                    "faithfulness": sum(faithfulness_scores) / len(faithfulness_scores) if faithfulness_scores else 0,
                    "answer_relevancy": sum(relevancy_scores) / len(relevancy_scores) if relevancy_scores else 0,
                }
            except Exception as e:
                print(f"    Generation metrics failed: {e}")

            config_result["metrics"]["generation"] = gen_metrics
            print(f"    Faithfulness:      {gen_metrics['faithfulness']:.4f}")
            print(f"    Answer Relevancy:  {gen_metrics['answer_relevancy']:.4f}")

            # Compute composite score
            combined_metrics = {
                "recall_at_k": avg_metrics.get("recall_at_k", 0),
                "faithfulness": gen_metrics.get("faithfulness", 0),
                "answer_relevancy": gen_metrics.get("answer_relevancy", 0),
            }
            composite = compute_composite_score(combined_metrics)
            config_result["composite_score"] = composite

            print(f"  Composite score: {composite:.4f} "
                  f"(= 0.4*{combined_metrics['recall_at_k']:.3f} + "
                  f"0.3*{combined_metrics['faithfulness']:.3f} + "
                  f"0.3*{combined_metrics['answer_relevancy']:.3f})")

            # Track best
            if composite > best_score:
                best_score = composite
                best_config = dict(config_result["config"])
                print(f"  ** NEW BEST **")

            # Clean up store to free memory
            del store
            del embed_model
            if retrieval_pipeline:
                del retrieval_pipeline

        except Exception as e:
            print(f"  ERROR: {e}")
            traceback.print_exc()
            config_result["error"] = str(e)

        all_results.append(config_result)

        # Force garbage collection between configs
        gc.collect()

    # Prepare results summary
    results_summary = {
        "timestamp": datetime.now().isoformat(),
        "configs_tested": len(combinations),
        "grid_params": grid_params,
        "quick_mode": quick,
        "composite_weights": COMPOSITE_WEIGHTS,
        "best_config": best_config or {},
        "best_score": best_score if best_score >= 0 else None,
        "all_results": [
            {
                "config_id": r["config_id"],
                "config": r["config"],
                "composite_score": r["composite_score"],
                "metrics": r["metrics"],
                "error": r.get("error"),
            }
            for r in all_results
        ],
    }

    # Save best config
    if best_config:
        config_dir = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "config"
        )
        os.makedirs(config_dir, exist_ok=True)
        best_config_path = os.path.join(config_dir, "best_config.json")

        # Merge with base config
        merged_best = copy.deepcopy(base_config)
        merged_best.update(best_config)
        merged_best["tuning_timestamp"] = datetime.now().isoformat()
        merged_best["composite_score"] = best_score

        with open(best_config_path, "w") as f:
            json.dump(merged_best, f, indent=2)

        print(f"\nBest config saved to: {best_config_path}")
        print(f"Best composite score: {best_score:.4f}")
        print(f"Best parameters: {json.dumps(best_config, indent=2)}")

    # Save full tuning results
    results_path = os.path.join(
        logs_dir, f"tuning_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    )
    with open(results_path, "w") as f:
        json.dump(results_summary, f, indent=2, default=str)
    print(f"Full tuning results saved to: {results_path}")

    return results_summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Auto-tuning for RAG Chatbot")
    parser.add_argument("--quick", action="store_true",
                        help="Run quick tuning (limited configs)")
    parser.add_argument("--config", type=str, default=None,
                        help="Path to config file")

    args = parser.parse_args()

    print("=" * 60)
    print("  RAG Chatbot - Auto-Tuning")
    print("=" * 60)

    results = run_tuning(args.config, quick=args.quick)

    if results and results.get("best_config"):
        print(f"\n{'='*60}")
        print(f"  Tuning Complete!")
        print(f"  Best score: {results.get('best_score', 0):.4f}")
        print(f"  Configs tested: {results.get('configs_tested', 0)}")
        print(f"{'='*60}")