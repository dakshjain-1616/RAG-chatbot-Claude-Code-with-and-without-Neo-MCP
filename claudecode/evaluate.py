#!/usr/bin/env python3
"""Run RAG evaluation benchmark.

Usage:
    python evaluate.py                              # auto-generate test cases
    python evaluate.py --test-file tests.json       # use custom test cases
    python evaluate.py --output results.json
"""
import json
import sys
from pathlib import Path

import click
from rich.console import Console
from rich.table import Table

sys.path.insert(0, str(Path(__file__).parent))
console = Console()


@click.command()
@click.option("--test-file", default=None, type=click.Path(), help="JSON file with test cases.")
@click.option("--n", default=10, show_default=True, help="Number of auto-generated test cases.")
@click.option("--output", default="data/eval_results.json", help="Output file for results.")
def evaluate(test_file, n, output):
    """Evaluate RAG quality with faithfulness, relevance, and recall metrics."""
    from src.config import get_config
    from src.evaluation.metrics import RAGEvaluator
    from src.improvement.optimizer import RetrievalOptimizer
    from rag_core import build_chain, build_components

    cfg = get_config()
    _, vector_store, _, _ = build_components(cfg)

    if vector_store.count() == 0:
        console.print("[red]No documents indexed. Run `python ingest.py` first.[/red]")
        sys.exit(1)

    # Load or generate test cases
    if test_file and Path(test_file).exists():
        with open(test_file) as f:
            test_cases = json.load(f)
        console.print(f"Loaded {len(test_cases)} test cases from {test_file}")
    else:
        console.print(f"Auto-generating {n} test cases from indexed documents...")
        optimizer = RetrievalOptimizer(log_path=cfg.log_path)
        all_chunks_raw = vector_store._collection.get(include=["documents", "metadatas"])
        chunks_dicts = [
            {"text": doc, "source": meta.get("source", "")}
            for doc, meta in zip(all_chunks_raw["documents"], all_chunks_raw["metadatas"])
        ]
        test_cases = optimizer.generate_test_cases(chunks_dicts, n=n)
        console.print(f"  Generated {len(test_cases)} test cases")
        auto_path = "data/auto_test_cases.json"
        Path(auto_path).parent.mkdir(exist_ok=True)
        with open(auto_path, "w") as f:
            json.dump(test_cases, f, indent=2)
        console.print(f"  Saved to {auto_path}")

    if not test_cases:
        console.print("[red]No test cases available.[/red]")
        sys.exit(1)

    # Run evaluation
    console.print(f"\nRunning evaluation on {len(test_cases)} questions...")
    chain = build_chain(cfg)
    evaluator = RAGEvaluator(model=cfg.evaluation.model)
    results = evaluator.run_benchmark(test_cases, chain)

    # Display results table
    table = Table(title="RAG Evaluation Results")
    table.add_column("Question", max_width=50)
    table.add_column("Faithfulness", justify="center")
    table.add_column("Relevance", justify="center")
    table.add_column("Overall", justify="center")

    for r in results["results"]:
        ev = r["evaluation"]
        f_score = ev.get("faithfulness", {}).get("score", "-")
        r_score = ev.get("answer_relevance", {}).get("score", "-")
        o_score = ev.get("overall_score", "-")

        def fmt(s):
            if isinstance(s, float):
                color = "green" if s >= 0.7 else "yellow" if s >= 0.4 else "red"
                return f"[{color}]{s:.2f}[/{color}]"
            return str(s)

        table.add_row(
            r["question"][:50],
            fmt(f_score),
            fmt(r_score),
            fmt(o_score),
        )

    console.print(table)

    avgs = results["averages"]
    console.print("\n[bold]Averages:[/bold]")
    for metric, score in avgs.items():
        bar = "█" * int(score * 20)
        console.print(f"  {metric:<20} {score:.3f}  {bar}")

    # Save results
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w") as f:
        json.dump(results, f, indent=2)
    console.print(f"\nResults saved to [green]{output}[/green]")


if __name__ == "__main__":
    evaluate()
