"""Gradio web UI for the RAG chatbot system.

Provides:
- Chat interface with message history
- File upload for ad-hoc document queries
- Expandable citation display
- Current configuration display
- Streaming responses
"""

import json
import os
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

import gradio as gr


# Global state
_pipeline = None
_engine = None
_chat_history = []
_config_cache = None


def get_config():
    global _config_cache
    if _config_cache is None:
        from config import get_config
        _config_cache = get_config()
    return _config_cache


def get_pipeline():
    global _pipeline
    if _pipeline is None:
        from retrieval import create_retrieval_pipeline
        _pipeline = create_retrieval_pipeline()
    return _pipeline


def get_engine():
    global _engine
    if _engine is None:
        from generation import create_generation_engine
        _engine = create_generation_engine()
    return _engine


def process_message(message: str, history: List[List[str]]) -> Tuple[str, List[List[str]]]:
    """Process a user message and return the response.

    Args:
        message: User message text.
        history: Chat history as list of [user, assistant] pairs.

    Returns:
        Tuple of (empty string for input clear, updated history).
    """
    global _chat_history

    if not message or not message.strip():
        return "", history

    # Add user message to history
    history = history or []
    history.append([message, None])

    yield "", history

    try:
        cfg = get_config()
        pipeline = get_pipeline()
        engine = get_engine()

        # Convert Gradio history to chat format for context
        chat_ctx = []
        for h in history[:-1]:  # Exclude current question
            if h[0]:
                chat_ctx.append({"role": "user", "content": h[0]})
            if h[1]:
                chat_ctx.append({"role": "assistant", "content": h[1]})

        # Retrieve context
        top_k = cfg.get("top_k", 10)
        results, context = pipeline.retrieve_with_context(message, top_k=top_k)

        if not results:
            response = "I couldn't find relevant information about that in the documents."
            history[-1][1] = response
            yield "", history
            return

        # Generate answer
        result = engine.generate(message, context, chat_ctx)
        answer = result.answer

        # Format citations
        if result.citations:
            answer += "\n\n**Citations:**"
            for c in result.citations:
                answer += f"\n- 📄 **{c.source_file}** ({c.page_chunk})"
                if c.excerpt:
                    answer += f"\n  > *{c.excerpt[:100]}...*"

        history[-1][1] = answer
        yield "", history

    except Exception as e:
        error_msg = f"Error processing your question: {str(e)}"
        history[-1][1] = error_msg
        yield "", history


def process_file(file_obj) -> str:
    """Process an uploaded file and add to vector store.

    Args:
        file_obj: Uploaded file object from Gradio.

    Returns:
        Status message.
    """
    if file_obj is None:
        return "No file uploaded."

    try:
        from ingestion import parse_document
        from vector_store import VectorStore

        filepath = file_obj.name if hasattr(file_obj, 'name') else str(file_obj)

        # Parse the document
        chunks = parse_document(filepath)
        if not chunks:
            return f"No text could be extracted from {os.path.basename(filepath)}."

        # Add to vector store
        chroma_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chroma_db")
        store = VectorStore(persist_directory=chroma_dir)
        store.add_chunks(chunks)

        # Reset pipeline to pick up new chunks
        global _pipeline
        _pipeline = None

        return f"✅ Ingested '{os.path.basename(filepath)}' - {len(chunks)} chunks added to the knowledge base."

    except Exception as e:
        return f"❌ Error processing file: {str(e)}"


def get_config_display() -> str:
    """Get formatted configuration display."""
    cfg = get_config()
    cfg_dict = cfg.to_dict() if hasattr(cfg, 'to_dict') else {}
    lines = ["### Current Configuration\n"]
    for key in ["chunk_size", "overlap", "top_k", "hybrid_weight",
                "rerank_top_k", "use_local_llm", "llm_model_name"]:
        if key in cfg_dict:
            lines.append(f"- **{key}**: `{cfg_dict[key]}`")

    # Check if best_config exists
    best_config_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "config", "best_config.json"
    )
    if os.path.exists(best_config_path):
        try:
            with open(best_config_path) as f:
                best = json.load(f)
            lines.append("\n### Best Tuned Configuration")
            for key in ["chunk_size", "overlap", "top_k", "hybrid_weight",
                        "rerank_top_k", "composite_score"]:
                if key in best:
                    lines.append(f"- **{key}**: `{best[key]}`")
        except Exception:
            pass

    return "\n".join(lines)


def get_stats_display() -> str:
    """Get knowledge base statistics."""
    try:
        from vector_store import VectorStore
        chroma_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chroma_db")
        store = VectorStore(persist_directory=chroma_dir)
        count = store.count()
        return f"### Knowledge Base\n\n- **Documents stored**: {count} chunks"
    except Exception as e:
        return f"### Knowledge Base\n\nError: {e}"


def create_ui() -> gr.Blocks:
    """Create the Gradio web UI.

    Returns:
        Gradio Blocks interface.
    """
    with gr.Blocks(
        title="RAG Chatbot",
    ) as ui:
        gr.Markdown(
            "# 📚 RAG Chatbot\n"
            "Ask questions about your documents. The system retrieves relevant context "
            "and generates answers with citations."
        )

        with gr.Row():
            # Main chat column
            with gr.Column(scale=3):
                chatbot = gr.Chatbot(
                    label="Conversation",
                    height=500,
                    buttons=["copy"],
                )

                with gr.Row():
                    msg = gr.Textbox(
                        label="Your question",
                        placeholder="Ask a question about your documents...",
                        scale=4,
                        container=False,
                    )
                    send_btn = gr.Button("Send", variant="primary", scale=1, min_width=100)

                with gr.Row():
                    clear_btn = gr.Button("🗑️ Clear History")
                    stop_btn = gr.Button("⏹️ Stop")

            # Side panel
            with gr.Column(scale=1):
                with gr.Tab("Upload"):
                    file_input = gr.File(
                        label="Upload Document",
                        file_types=[".pdf", ".txt", ".docx", ".md", ".html", ".csv", ".json"],
                    )
                    upload_status = gr.Textbox(label="Status", interactive=False)

                with gr.Tab("Config"):
                    config_display = gr.Markdown(get_config_display())

                with gr.Tab("Stats"):
                    stats_display = gr.Markdown(get_stats_display())

        # Event handlers
        def respond(message, history):
            for result in process_message(message, history):
                yield result

        def clear_history():
            global _chat_history
            _chat_history = []
            return [], ""

        def handle_upload(file):
            status = process_file(file)
            # Refresh config and stats
            return status, get_config_display(), get_stats_display()

        # Wire up events
        msg.submit(respond, [msg, chatbot], [msg, chatbot])
        send_btn.click(respond, [msg, chatbot], [msg, chatbot])
        clear_btn.click(clear_history, None, [chatbot, msg])

        file_input.upload(
            handle_upload,
            [file_input],
            [upload_status, config_display, stats_display],
        )

        gr.Markdown(
            "---\n"
            "💡 **Tips:** Upload documents using the Upload tab to add to the knowledge base. "
            "Check Config to see current settings. All answers include source citations."
        )

    return ui


# For direct execution
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="RAG Chatbot Web UI")
    parser.add_argument("--port", type=int, default=7860,
                        help="Port to run the server on (default: 7860)")
    parser.add_argument("--share", action="store_true",
                        help="Create a public share link")
    parser.add_argument("--debug", action="store_true",
                        help="Enable debug mode")

    args = parser.parse_args()

    print(f"Starting RAG Chatbot Web UI on port {args.port}...")
    print(f"Open http://localhost:{args.port} in your browser")
    print("Press Ctrl+C to stop")

    ui = create_ui()
    ui.launch(
        server_port=args.port,
        share=args.share,
        debug=args.debug,
        theme=gr.themes.Soft(),
    )