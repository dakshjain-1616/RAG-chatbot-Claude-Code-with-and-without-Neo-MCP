#!/usr/bin/env python3
"""Unified entrypoint for the RAG chatbot system.

Usage:
    python main.py ingest              - Ingest documents
    python main.py ask "question"      - Ask a question
    python main.py chat                - Interactive chat mode
    python main.py evaluate            - Run evaluation
    python main.py tune                - Run auto-tuning
    python main.py webui               - Launch Gradio web UI
    python main.py setup               - Generate sample documents and ingest
"""

import os
import sys


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    command = sys.argv[1]
    args = sys.argv[2:]

    if command == "ingest":
        from cli import cmd_ingest
        import argparse

        parser = argparse.ArgumentParser()
        parser.add_argument("--dir", type=str, default=None)
        parser.add_argument("--config", type=str, default=None)
        parsed, _ = parser.parse_known_args(args)
        cmd_ingest(parsed)

    elif command == "ask":
        from cli import cmd_ask
        import argparse

        parser = argparse.ArgumentParser()
        parser.add_argument("question", type=str, nargs="?")
        parser.add_argument("--top-k", type=int, default=None)
        parser.add_argument("--config", type=str, default=None)
        parser.add_argument("--no-rerank", action="store_true")
        parsed, _ = parser.parse_known_args(args)

        # Handle question as positional
        if not parsed.question and args and not args[0].startswith("--"):
            parsed.question = args[0]

        cmd_ask(parsed)

    elif command == "chat":
        from cli import cmd_chat
        import argparse

        parser = argparse.ArgumentParser()
        parser.add_argument("--config", type=str, default=None)
        parsed, _ = parser.parse_known_args(args)
        cmd_chat(parsed)

    elif command == "evaluate":
        from cli import cmd_evaluate
        import argparse

        parser = argparse.ArgumentParser()
        parser.add_argument("--config", type=str, default=None)
        parser.add_argument("--queries", type=str, default=None)
        parsed, _ = parser.parse_known_args(args)
        cmd_evaluate(parsed)

    elif command == "tune":
        from cli import cmd_tune
        import argparse

        parser = argparse.ArgumentParser()
        parser.add_argument("--config", type=str, default=None)
        parser.add_argument("--quick", action="store_true")
        parsed, _ = parser.parse_known_args(args)
        cmd_tune(parsed)

    elif command == "webui":
        from app import create_ui
        import argparse

        parser = argparse.ArgumentParser()
        parser.add_argument("--port", type=int, default=7860)
        parser.add_argument("--share", action="store_true")
        parser.add_argument("--debug", action="store_true")
        parsed, _ = parser.parse_known_args(args)

        print(f"Starting RAG Chatbot Web UI on port {parsed.port}...")
        print(f"Open http://localhost:{parsed.port} in your browser")
        print("Press Ctrl+C to stop")

        ui = create_ui()
        ui.launch(
            server_port=parsed.port,
            share=parsed.share,
            debug=parsed.debug,
        )

    elif command == "setup":
        print("Setting up RAG Chatbot System...")
        print("=" * 50)

        # Generate sample documents
        from ingestion import generate_sample_documents

        input_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "input_docs")
        generate_sample_documents(input_dir)
        print(f"✅ Sample documents generated in {input_dir}")

        # Ingest documents
        from cli import cmd_ingest
        import argparse

        class Args:
            dir = None
            config = None

        cmd_ingest(Args())
        print("✅ Documents ingested into vector store")

        print("\nSetup complete! You can now:")
        print("  python main.py ask 'What is artificial intelligence?'")
        print("  python main.py chat")
        print("  python main.py webui")

    else:
        print(f"Unknown command: {command}")
        print(__doc__)
        sys.exit(1)


if __name__ == "__main__":
    main()