#!/usr/bin/env python3
"""CLI interface for the RAG chatbot system.

Commands:
  ingest    - Walk input_docs/, parse all files, store in vector DB
  ask       - Ask a question (retrieve + generate + show citations)
  chat      - Interactive REPL with history
  evaluate  - Run evaluation on test queries
  tune      - Run auto-tuning
"""

import argparse
import os
import sys
from typing import List, Optional


def main():
    parser = argparse.ArgumentParser(
        description="General-purpose RAG Chatbot System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python cli.py ingest
  python cli.py ask "What is artificial intelligence?"
  python cli.py chat
  python cli.py evaluate
  python cli.py tune
        """,
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # ingest command
    ingest_parser = subparsers.add_parser("ingest", help="Ingest documents from input_docs/")
    ingest_parser.add_argument(
        "--dir", type=str, default=None,
        help="Directory containing documents (default: input_docs/)",
    )
    ingest_parser.add_argument(
        "--config", type=str, default=None,
        help="Path to config file",
    )

    # ask command
    ask_parser = subparsers.add_parser("ask", help="Ask a question")
    ask_parser.add_argument("question", type=str, nargs="?", help="Question to ask")
    ask_parser.add_argument(
        "--top-k", type=int, default=None,
        help="Number of results to retrieve",
    )
    ask_parser.add_argument(
        "--config", type=str, default=None,
        help="Path to config file",
    )
    ask_parser.add_argument(
        "--no-rerank", action="store_true",
        help="Disable reranking",
    )

    # chat command
    chat_parser = subparsers.add_parser("chat", help="Interactive chat mode")
    chat_parser.add_argument(
        "--config", type=str, default=None,
        help="Path to config file",
    )

    # evaluate command
    eval_parser = subparsers.add_parser("evaluate", help="Run evaluation")
    eval_parser.add_argument(
        "--config", type=str, default=None,
        help="Path to config file",
    )
    eval_parser.add_argument(
        "--queries", type=str, default=None,
        help="Path to eval_queries.json",
    )

    # tune command
    tune_parser = subparsers.add_parser("tune", help="Run auto-tuning")
    tune_parser.add_argument(
        "--config", type=str, default=None,
        help="Path to config file",
    )
    tune_parser.add_argument(
        "--quick", action="store_true",
        help="Run quick tuning with limited configs",
    )

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    if args.command == "ingest":
        return cmd_ingest(args)
    elif args.command == "ask":
        return cmd_ask(args)
    elif args.command == "chat":
        return cmd_chat(args)
    elif args.command == "evaluate":
        return cmd_evaluate(args)
    elif args.command == "tune":
        return cmd_tune(args)


def cmd_ingest(args):
    """Ingest documents from input_docs/ into the vector store."""
    from config import get_config
    from ingestion import parse_document, generate_sample_documents

    cfg = get_config(args.config)
    input_dir = args.dir or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "input_docs"
    )

    # Generate sample docs if directory is empty
    if not os.path.exists(input_dir) or not any(
        f.endswith((".pdf", ".txt", ".docx", ".md", ".html", ".csv", ".json"))
        for f in os.listdir(input_dir)
    ):
        print("No documents found. Generating sample documents...")
        generate_sample_documents(input_dir)
        print(f"Sample documents generated in {input_dir}")

    # Parse all documents
    all_chunks = []
    supported_exts = {".pdf", ".txt", ".docx", ".md", ".html", ".csv", ".json"}

    for root, dirs, files in os.walk(input_dir):
        for fname in sorted(files):
            ext = os.path.splitext(fname)[1].lower()
            if ext in supported_exts:
                fpath = os.path.join(root, fname)
                print(f"  Parsing: {fname}")
                try:
                    chunks = parse_document(fpath)
                    all_chunks.extend(chunks)
                    print(f"    -> {len(chunks)} chunks")
                except Exception as e:
                    print(f"    -> ERROR: {e}")

    print(f"\nTotal chunks parsed: {len(all_chunks)}")

    if not all_chunks:
        print("No chunks to ingest. Aborting.")
        return

    # Create embeddings and store
    from embeddings import EmbeddingModel
    from vector_store import VectorStore

    print("\nCreating embeddings...")
    embed_model = EmbeddingModel()

    print("Storing in vector database...")
    store = VectorStore(persist_directory=os.path.join(os.path.dirname(os.path.abspath(__file__)), "chroma_db"))
    store.add_chunks(all_chunks)

    print(f"\nIngestion complete! {store.count()} chunks stored in vector database.")


def cmd_ask(args):
    """Ask a question and get an answer with citations."""
    from config import get_config
    from retrieval import create_retrieval_pipeline
    from generation import create_generation_engine, GenerationEngine

    if not args.question:
        print("Please provide a question.")
        sys.exit(1)

    cfg = get_config(args.config)
    top_k = args.top_k or cfg.get("top_k", 10)

    print(f"Query: {args.question}")
    print("Retrieving relevant context...")

    pipeline = create_retrieval_pipeline(args.config)
    # Disable reranker in pipeline if --no-rerank is set
    if args.no_rerank:
        pipeline._reranker = None
        pipeline.reranker_model_name = ""

    results, context = pipeline.retrieve_with_context(
        args.question,
        top_k=top_k,
    )

    print(f"  Retrieved {len(results)} relevant chunks")

    if not results:
        print("No relevant context found. Cannot generate answer.")
        return

    print("Generating answer...")
    engine = create_generation_engine(args.config)
    result = engine.generate(args.question, context)

    print(f"\n=== Answer ===\n")
    print(result.answer)

    if result.citations:
        print(f"\n=== Citations ({len(result.citations)}) ===")
        for i, c in enumerate(result.citations, 1):
            print(f"  [{i}] Source: {c.source_file}")
            print(f"      {c.page_chunk}")
            if c.excerpt:
                print(f"      '{c.excerpt[:120]}'")
            print()

    # Show retrieved chunks
    print(f"\n=== Retrieved Context ({len(results)} chunks) ===")
    for i, r in enumerate(results, 1):
        text_preview = r["text"][:100].replace("\n", " ")
        print(f"  [{i}] Score: {r['score']:.4f} | {r.get('source', 'unknown')}")
        print(f"      {text_preview}...")
        print()


def cmd_chat(args):
    """Interactive chat mode with history."""
    from config import get_config
    from retrieval import create_retrieval_pipeline
    from generation import create_generation_engine

    cfg = get_config(args.config)

    print("=" * 60)
    print("  RAG Chatbot - Interactive Mode")
    print("  Type 'quit' or 'exit' to exit")
    print("  Type 'clear' to clear history")
    print("=" * 60)
    print()

    pipeline = create_retrieval_pipeline(args.config)
    engine = create_generation_engine(args.config)
    chat_history = []

    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not question:
            continue
        if question.lower() in ("quit", "exit"):
            print("Goodbye!")
            break
        if question.lower() == "clear":
            chat_history = []
            print("History cleared.")
            continue

        print("\nAssistant: ", end="", flush=True)

        # Retrieve context
        results, context = pipeline.retrieve_with_context(question, top_k=cfg.get("top_k", 10))

        if not results:
            print("I couldn't find relevant information about that in the documents.")
            continue

        # Generate with chat history
        result = engine.generate(question, context, chat_history)

        # Stream-like output (local model doesn't support true streaming well)
        print(result.answer)

        if result.citations:
            print(f"\n  Citations:")
            for c in result.citations:
                print(f"    [{c.source_file}, {c.page_chunk}]")

        # Update chat history
        chat_history.append({"role": "user", "content": question})
        chat_history.append({"role": "assistant", "content": result.answer})

        # Keep history manageable
        if len(chat_history) > 20:
            chat_history = chat_history[-20:]


def cmd_evaluate(args):
    """Run evaluation on test queries."""
    from config import get_config
    from evaluation import run_evaluation

    cfg = get_config(args.config)
    queries_file = args.queries

    print("Running evaluation...")
    report = run_evaluation(cfg, queries_file)

    print(f"\n=== Evaluation Report ===")
    print(f"Timestamp: {report.get('timestamp', 'N/A')}")
    print(f"Total queries: {report.get('total_queries', 0)}")

    if "retrieval_metrics" in report:
        rm = report["retrieval_metrics"]
        print(f"\n--- Retrieval Metrics ---")
        print(f"  Precision@K: {rm.get('precision_at_k', 0):.4f}")
        print(f"  Recall@K:    {rm.get('recall_at_k', 0):.4f}")
        print(f"  MRR:         {rm.get('mrr', 0):.4f}")
        print(f"  NDCG:        {rm.get('ndcg', 0):.4f}")

    if "generation_metrics" in report:
        gm = report["generation_metrics"]
        print(f"\n--- Generation Metrics ---")
        print(f"  Faithfulness:      {gm.get('faithfulness', 0):.4f}")
        print(f"  Answer Relevancy:  {gm.get('answer_relevancy', 0):.4f}")
        print(f"  Context Precision: {gm.get('context_precision', 0):.4f}")
        print(f"  Context Recall:    {gm.get('context_recall', 0):.4f}")

    print(f"\nReport saved to: {report.get('report_path', 'N/A')}")


def cmd_tune(args):
    """Run auto-tuning."""
    from config import get_config
    from auto_tune import run_tuning

    cfg = get_config(args.config)
    quick = args.quick

    print("Running auto-tuning...")
    results = run_tuning(cfg, quick=quick)

    if results:
        best = results.get("best_config", {})
        print(f"\n=== Best Configuration ===")
        for k, v in best.items():
            print(f"  {k}: {v}")
        if "best_score" in results:
            print(f"  Composite score: {results['best_score']:.4f}")
        print(f"\nConfigurations tested: {results.get('configs_tested', 0)}")
        print(f"Best config saved to: config/best_config.json")
    else:
        print("Tuning did not produce results. Check logs for details.")


if __name__ == "__main__":
    main()