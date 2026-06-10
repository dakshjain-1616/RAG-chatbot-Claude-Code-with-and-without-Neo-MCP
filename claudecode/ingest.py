#!/usr/bin/env python3
"""Ingest documents into the RAG vector store.

Usage:
    python ingest.py path/to/docs/
    python ingest.py file.pdf file2.md
    python ingest.py --chunk-size 256 --overlap 32 docs/
"""
import sys
from pathlib import Path

import click
from rich.console import Console
from rich.progress import track
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))

console = Console()


@click.command()
@click.argument("paths", nargs=-1, required=True, type=click.Path(exists=True))
@click.option("--chunk-size", default=512, show_default=True, help="Characters per chunk.")
@click.option("--overlap", default=64, show_default=True, help="Overlap between chunks.")
@click.option("--splitter", default="recursive", type=click.Choice(["recursive", "semantic"]),
              show_default=True, help="Chunking strategy.")
@click.option("--recursive/--no-recursive", default=True, help="Recurse into subdirectories.")
def ingest(paths, chunk_size, overlap, splitter, recursive):
    """Ingest documents into the RAG index."""
    from src.config import get_config
    from src.ingestion.chunker import chunk_documents
    from src.ingestion.loaders import SUPPORTED_EXTENSIONS, load_directory, load_document
    from rag_core import build_components

    cfg = get_config()
    cfg.chunking.chunk_size = chunk_size
    cfg.chunking.chunk_overlap = overlap

    console.print(f"[bold cyan]RAG Ingestion[/bold cyan]")
    console.print(f"  Chunk size: {chunk_size}, overlap: {overlap}, splitter: {splitter}")
    console.print(f"  Supported formats: {', '.join(sorted(SUPPORTED_EXTENSIONS))}\n")

    # Collect all documents
    all_docs = []
    for p in paths:
        path = Path(p)
        if path.is_dir():
            console.print(f"Loading directory: [green]{path}[/green]")
            docs = load_directory(path, recursive=recursive)
            console.print(f"  Found {len(docs)} document pages/files")
            all_docs.extend(docs)
        else:
            console.print(f"Loading file: [green]{path}[/green]")
            try:
                docs = load_document(path)
                all_docs.extend(docs)
            except ValueError as e:
                console.print(f"  [yellow]Skipped: {e}[/yellow]")

    if not all_docs:
        console.print("[red]No documents loaded. Check paths and file types.[/red]")
        sys.exit(1)

    console.print(f"\n[bold]Loaded {len(all_docs)} document sections[/bold]")

    # Chunk
    console.print(f"Chunking with strategy=[bold]{splitter}[/bold]...")
    embedder, vector_store, bm25_index, _ = build_components(cfg)
    emb = embedder if splitter == "semantic" else None
    chunks = chunk_documents(all_docs, chunk_size, overlap, splitter=splitter, embedder=emb)
    console.print(f"  Created {len(chunks)} chunks")

    # Store in vector store (batched)
    console.print("Indexing into vector store...")
    batch_size = 256
    for i in track(range(0, len(chunks), batch_size), description="Embedding"):
        vector_store.add_chunks(chunks[i : i + batch_size])

    # Store in BM25
    console.print("Building BM25 index...")
    bm25_index.add_chunks(chunks)
    bm25_index.save(cfg.bm25_path)

    console.print(f"\n[bold green]Done![/bold green]")
    console.print(f"  Vector store: {vector_store.count()} chunks")
    console.print(f"  BM25 index:   {len(bm25_index)} chunks")
    console.print(f"  Sources:")
    for src in vector_store.list_sources():
        console.print(f"    • {src}")


if __name__ == "__main__":
    ingest()
