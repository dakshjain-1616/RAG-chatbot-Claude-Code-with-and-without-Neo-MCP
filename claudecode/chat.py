#!/usr/bin/env python3
"""Interactive CLI chat with the RAG chatbot.

Usage:
    python chat.py
    python chat.py --hyde               # use HyDE query transformation
    python chat.py --multi-query        # use multi-query retrieval
    python chat.py --no-stream          # get full response at once
"""
import os
import sys
from pathlib import Path

import click
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.text import Text

sys.path.insert(0, str(Path(__file__).parent))
console = Console()


def _print_citations(citations: list[dict]) -> None:
    if not citations:
        return
    lines = []
    for c in citations:
        line = f"  [Source {c['number']}] {Path(c['source']).name}"
        if c.get("page"):
            line += f" — page {c['page']}"
        lines.append(line)
    console.print(Panel("\n".join(lines), title="[dim]Sources[/dim]", border_style="dim"))


@click.command()
@click.option("--top-k", default=6, show_default=True, help="Chunks to retrieve per query.")
@click.option("--hyde", is_flag=True, help="Use HyDE (Hypothetical Document Embeddings).")
@click.option("--multi-query", is_flag=True, help="Use multi-query retrieval.")
@click.option("--rerank/--no-rerank", default=False, help="Cross-encoder reranking.")
@click.option("--stream/--no-stream", default=True, help="Stream response tokens.")
def chat(top_k, hyde, multi_query, rerank, stream):
    """Start an interactive RAG chat session."""
    from src.config import get_config
    from rag_core import build_chain

    cfg = get_config()
    cfg.retrieval.top_k = top_k
    cfg.retrieval.use_hyde = hyde
    cfg.retrieval.use_multi_query = multi_query
    cfg.retrieval.rerank = rerank

    console.print(Panel.fit(
        "[bold cyan]RAG Chatbot[/bold cyan]\n"
        f"Model: [green]{cfg.generation.model}[/green]  "
        f"Top-K: [green]{top_k}[/green]  "
        f"HyDE: [green]{hyde}[/green]  "
        f"Multi-query: [green]{multi_query}[/green]\n"
        "[dim]Type 'exit' or Ctrl-C to quit. Type '/sources' to list indexed docs.[/dim]",
        border_style="cyan",
    ))

    chain = build_chain(cfg)

    from rag_core import build_components
    _, vector_store, bm25_index, _ = build_components(cfg)

    if vector_store.count() == 0:
        console.print("[yellow]Warning: No documents indexed. Run `python ingest.py <path>` first.[/yellow]\n")

    while True:
        try:
            query = console.input("[bold blue]You:[/bold blue] ").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Goodbye.[/dim]")
            break

        if not query:
            continue

        if query.lower() in ("exit", "quit", "q"):
            console.print("[dim]Goodbye.[/dim]")
            break

        if query == "/sources":
            sources = vector_store.list_sources()
            if sources:
                for s in sources:
                    console.print(f"  • {s}")
            else:
                console.print("[yellow]No documents indexed yet.[/yellow]")
            continue

        console.print("[bold green]Assistant:[/bold green]")

        if stream:
            full_text = ""
            try:
                for chunk in chain.stream(query):
                    console.print(chunk, end="")
                    full_text += chunk
            except Exception as e:
                console.print(f"\n[red]Error: {e}[/red]")
                continue
            console.print()
            _print_citations(chain.last_citations)
        else:
            try:
                result = chain.invoke(query)
                console.print(Markdown(result["answer"]))
                _print_citations(result["citations"])
            except Exception as e:
                console.print(f"[red]Error: {e}[/red]")
                continue

        console.print()


if __name__ == "__main__":
    chat()
