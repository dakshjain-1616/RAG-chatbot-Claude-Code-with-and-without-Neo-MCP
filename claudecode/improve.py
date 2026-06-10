#!/usr/bin/env python3
"""Auto-improve retrieval quality by analyzing logs and tuning parameters.

Usage:
    python improve.py analyze           # analyze retrieval logs, print recommendations
    python improve.py tune-chunks       # A/B test chunk sizes (requires indexed docs)
    python improve.py gen-tests --n 20  # generate synthetic test cases
"""
import json
import sys
from pathlib import Path

import click
from rich.console import Console
from rich.panel import Panel

sys.path.insert(0, str(Path(__file__).parent))
console = Console()


@click.group()
def cli():
    """Retrieval quality improvement tools."""


@cli.command()
def analyze():
    """Analyze retrieval logs and get improvement recommendations."""
    from src.config import get_config
    from src.improvement.optimizer import RetrievalOptimizer

    cfg = get_config()
    optimizer = RetrievalOptimizer(log_path=cfg.log_path)

    console.print("[bold cyan]Analyzing retrieval logs...[/bold cyan]")
    analysis = optimizer.analyze_patterns()

    console.print(Panel(
        f"Total queries:     {analysis['total_queries']}\n"
        f"Avg top score:     {analysis.get('avg_top_score', 0):.4f}\n"
        f"Top sources:       {analysis.get('top_sources', [])}\n"
        f"Low-coverage Qs:   {len(analysis.get('low_coverage_queries', []))}",
        title="Retrieval Statistics",
    ))

    low_q = analysis.get("low_coverage_queries", [])
    if low_q:
        console.print("\n[yellow]Low-coverage queries (consider improving chunking/index):[/yellow]")
        for q in low_q[:5]:
            console.print(f"  • {q}")

    console.print("\n[bold]Generating recommendations...[/bold]")
    suggestions = optimizer.suggest_improvements(analysis)
    for i, s in enumerate(suggestions, 1):
        console.print(f"  {i}. {s}")

    console.print("\n[dim]Tip: Apply suggestions by editing src/config.py or passing flags to chat.py[/dim]")


@cli.command()
@click.option("--sizes", default="256,512,1024", help="Comma-separated chunk sizes to test.")
@click.option("--n-tests", default=5, show_default=True, help="Test cases per chunk size.")
def tune_chunks(sizes, n_tests):
    """A/B test different chunk sizes on auto-generated questions."""
    from src.config import get_config
    from src.evaluation.metrics import RAGEvaluator
    from src.improvement.optimizer import RetrievalOptimizer
    from src.ingestion.loaders import load_directory
    from rag_core import build_components

    cfg = get_config()
    _, vector_store, _, _ = build_components(cfg)

    if vector_store.count() == 0:
        console.print("[red]No documents indexed. Run `python ingest.py` first.[/red]")
        sys.exit(1)

    chunk_sizes = [int(s.strip()) for s in sizes.split(",")]
    console.print(f"[bold cyan]Testing chunk sizes: {chunk_sizes}[/bold cyan]")

    # Get source documents
    all_meta = vector_store._collection.get(include=["metadatas"])["metadatas"]
    sources = sorted({m.get("source", "") for m in all_meta})
    console.print(f"Re-ingesting {len(sources)} source files for each chunk size...")

    documents = []
    from src.ingestion.loaders import load_document
    for src in sources:
        try:
            documents.extend(load_document(src))
        except Exception as e:
            console.print(f"  [yellow]Skipped {src}: {e}[/yellow]")

    if not documents:
        console.print("[red]Could not reload source documents.[/red]")
        sys.exit(1)

    # Generate test cases once
    optimizer = RetrievalOptimizer(log_path=cfg.log_path)
    all_chunks_raw = vector_store._collection.get(include=["documents", "metadatas"])
    chunk_dicts = [
        {"text": doc, "source": meta.get("source", "")}
        for doc, meta in zip(all_chunks_raw["documents"], all_chunks_raw["metadatas"])
    ]
    test_cases = optimizer.generate_test_cases(chunk_dicts, n=n_tests)
    if not test_cases:
        console.print("[red]Could not generate test cases.[/red]")
        sys.exit(1)
    console.print(f"Generated {len(test_cases)} test cases")

    # Test each chunk size
    evaluator = RAGEvaluator(model=cfg.evaluation.model)
    results = {}

    for size in chunk_sizes:
        console.print(f"\n[bold]Testing chunk_size={size}...[/bold]")
        from src.ingestion.chunker import chunk_documents as do_chunk
        from src.retrieval.bm25 import BM25Index
        from src.retrieval.embedder import Embedder
        from src.retrieval.retriever import HybridRetriever
        from src.retrieval.store import VectorStore
        from src.generation.chain import RAGChain
        import tempfile, os

        emb = Embedder()
        tmpdir = tempfile.mkdtemp()
        vs = VectorStore(f"eval_{size}", tmpdir, emb)
        bm = BM25Index()
        chunks = do_chunk(documents, chunk_size=size, chunk_overlap=size // 8)
        vs.add_chunks(chunks)
        bm.add_chunks(chunks)

        retriever = HybridRetriever(vs, bm, top_k=cfg.retrieval.top_k)
        chain = RAGChain(retriever=retriever, model=cfg.generation.model)
        bench = evaluator.run_benchmark(test_cases, chain)
        results[size] = bench["averages"]
        console.print(f"  {bench['averages']}")

    best = max(results, key=lambda s: results[s].get("faithfulness", 0))
    console.print(f"\n[bold green]Best chunk size: {best}[/bold green]")
    console.print("Update src/config.py: ChunkConfig(chunk_size={best})")

    out = "data/chunk_tune_results.json"
    Path(out).parent.mkdir(exist_ok=True)
    with open(out, "w") as f:
        json.dump({"results": {str(k): v for k, v in results.items()}, "best": best}, f, indent=2)
    console.print(f"Results saved to [green]{out}[/green]")


@cli.command()
@click.option("--n", default=20, show_default=True, help="Number of test cases to generate.")
@click.option("--output", default="data/test_cases.json", help="Output JSON file.")
def gen_tests(n, output):
    """Generate synthetic test cases from the current index."""
    from src.config import get_config
    from src.improvement.optimizer import RetrievalOptimizer
    from rag_core import build_components

    cfg = get_config()
    _, vector_store, _, _ = build_components(cfg)

    if vector_store.count() == 0:
        console.print("[red]No documents indexed.[/red]")
        sys.exit(1)

    optimizer = RetrievalOptimizer(log_path=cfg.log_path)
    raw = vector_store._collection.get(include=["documents", "metadatas"])
    chunks = [
        {"text": doc, "source": meta.get("source", "")}
        for doc, meta in zip(raw["documents"], raw["metadatas"])
    ]
    test_cases = optimizer.generate_test_cases(chunks, n=n)

    Path(output).parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w") as f:
        json.dump(test_cases, f, indent=2)

    console.print(f"Generated {len(test_cases)} test cases → [green]{output}[/green]")
    for tc in test_cases[:3]:
        console.print(f"  Q: {tc.get('question', '')[:80]}")


if __name__ == "__main__":
    cli()
