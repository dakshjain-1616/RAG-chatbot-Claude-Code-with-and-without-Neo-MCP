"""Generation engine with citations for the RAG chatbot system.

Supports local HuggingFace models (Qwen2.5-1.5B-Instruct) and
configurable OpenRouter backend. Implements citation parsing and streaming.
"""

import json
import os
import re
import threading
import time
from typing import Any, Callable, Dict, Generator, List, Optional, Tuple

from config import get_config


class Citation:
    """Represents a citation extracted from generated text."""

    def __init__(self, source_file: str = "", page_chunk: str = "",
                 excerpt: str = ""):
        self.source_file = source_file
        self.page_chunk = page_chunk
        self.excerpt = excerpt

    def to_dict(self) -> Dict[str, str]:
        return {
            "source_file": self.source_file,
            "page_chunk": self.page_chunk,
            "excerpt": self.excerpt,
        }

    def __repr__(self) -> str:
        return f"[Source: {self.source_file}, {self.page_chunk}]"


class GenerationResult:
    """Result from the generation engine."""

    def __init__(self, answer: str = "", citations: List[Citation] = None,
                 context_used: str = "", query: str = ""):
        self.answer = answer
        self.citations = citations or []
        self.context_used = context_used
        self.query = query

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "answer": self.answer,
            "citations": [c.to_dict() for c in self.citations],
            "context_used": self.context_used[:500],
        }


class LocalLLM:
    """Wrapper for local HuggingFace models."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
        device: str = "cpu",
        max_new_tokens: int = 512,
        temperature: float = 0.7,
    ):
        self.model_name = model_name
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self._model = None
        self._tokenizer = None

    def _load(self):
        """Lazy-load the model and tokenizer."""
        if self._model is None:
            print(f"Loading local LLM: {self.model_name}")
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                trust_remote_code=True,
            )
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                device_map="auto" if self.device == "cuda" else None,
                torch_dtype="auto",
                trust_remote_code=True,
                low_cpu_mem_usage=True,
            )
            if self.device == "cpu":
                self._model = self._model.to("cpu")
            print(f"  Model loaded: {self.model_name}")
        return self._model, self._tokenizer

    def generate(self, prompt: str, stream: bool = False) -> str:
        """Generate text from a prompt.

        Args:
            prompt: Input prompt.
            stream: Whether to enable streaming (not used for local model).

        Returns:
            Generated text.
        """
        model, tokenizer = self._load()

        # Use chat template for instruction-tuned models
        try:
            messages = [
                {"role": "system", "content": "You are a helpful AI assistant. Answer based on the provided context. When you use specific information, cite the source using the format: [Source: filename, Page/Chunk N, 'relevant excerpt']. If the context doesn't contain enough information, say you couldn't find enough information."},
                {"role": "user", "content": prompt},
            ]
            # Apply chat template
            formatted_prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            inputs = tokenizer(formatted_prompt, return_tensors="pt", truncation=True, max_length=4096)
        except Exception:
            # Fallback to raw prompt if template fails
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=4096)

        if self.device == "cuda":
            inputs = {k: v.to("cuda") for k, v in inputs.items()}

        outputs = model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
            do_sample=self.temperature > 0,
            pad_token_id=tokenizer.eos_token_id,
        )

        response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        return response.strip()

    def generate_stream(self, prompt: str) -> Generator[str, None, None]:
        """Generate text with streaming (simulated for local model)."""
        text = self.generate(prompt, stream=False)
        # Simulate streaming by yielding chunks
        words = text.split(" ")
        chunk_size = max(1, len(words) // 20)
        for i in range(0, len(words), chunk_size):
            yield " ".join(words[i:i + chunk_size]) + " "
            time.sleep(0.01)


class GenerationEngine:
    """Generation engine that produces answers with citations."""

    def __init__(
        self,
        use_local_llm: bool = True,
        llm_model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
        temperature: float = 0.7,
        max_new_tokens: int = 512,
        openrouter_api_key: Optional[str] = None,
        openrouter_model: str = "meta-llama/llama-3.2-3b-instruct:free",
    ):
        """Initialize the generation engine.

        Args:
            use_local_llm: Whether to use local HuggingFace model.
            llm_model_name: Name of the local model.
            temperature: Generation temperature.
            max_new_tokens: Maximum tokens to generate.
            openrouter_api_key: API key for OpenRouter (optional).
            openrouter_model: Model name on OpenRouter.
        """
        self.use_local_llm = use_local_llm
        self.llm_model_name = llm_model_name
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self.openrouter_api_key = openrouter_api_key or os.environ.get("OPENROUTER_API_KEY", "")
        self.openrouter_model = openrouter_model
        self._local_llm: Optional[LocalLLM] = None

    def _get_local_llm(self) -> LocalLLM:
        """Get or create the local LLM instance."""
        if self._local_llm is None:
            self._local_llm = LocalLLM(
                model_name=self.llm_model_name,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
            )
        return self._local_llm

    def generate_with_llm(self, prompt: str) -> str:
        """Generate text using the configured LLM backend.

        Args:
            prompt: Input prompt.

        Returns:
            Generated text.
        """
        if self.use_local_llm:
            llm = self._get_local_llm()
            return llm.generate(prompt)
        elif self.openrouter_api_key:
            return self._generate_openrouter(prompt)
        else:
            # Fallback: try local LLM
            print("Warning: No API key configured, falling back to local LLM")
            self.use_local_llm = True
            llm = self._get_local_llm()
            return llm.generate(prompt)

    def _generate_openrouter(self, prompt: str) -> str:
        """Generate text using OpenRouter API."""
        import requests

        headers = {
            "Authorization": f"Bearer {self.openrouter_api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/rag-chatbot",
        }

        data = {
            "model": self.openrouter_model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": self.max_new_tokens,
            "temperature": self.temperature,
        }

        try:
            response = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers=headers,
                json=data,
                timeout=60,
            )
            if response.status_code == 200:
                return response.json()["choices"][0]["message"]["content"].strip()
            else:
                print(f"OpenRouter API error: {response.status_code} - {response.text}")
                return ""
        except Exception as e:
            print(f"OpenRouter request failed: {e}")
            return ""

    def build_prompt(
        self, query: str, context: str, chat_history: Optional[List[Dict[str, str]]] = None
    ) -> str:
        """Build a prompt for the LLM with context and instructions.

        Args:
            query: User query.
            context: Retrieved context string with source citations.
            chat_history: Optional list of {"role": ..., "content": ...} for chat.

        Returns:
            Formatted prompt string.
        """
        if chat_history:
            history_text = "\n".join([
                f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}"
                for m in chat_history[-5:]  # Last 5 messages
            ])
            history_section = f"Conversation history:\n{history_text}\n\n"
        else:
            history_section = ""

        prompt = f"""You are a helpful AI assistant that answers questions based on provided context.

{history_section}Context:
{context}

Question: {query}

Instructions:
- Answer based ONLY on the provided context.
- If the context doesn't contain enough information, say "I couldn't find enough information about that in the provided documents."
- When you use specific information, cite the source using this format:
  [Source: filename, Page/Chunk N, 'relevant excerpt from the text']
- Keep citations brief but specific enough to verify.
- Be concise, accurate, and helpful.

Answer:"""
        return prompt

    def parse_citations(self, text: str) -> Tuple[str, List[Citation]]:
        """Parse citations from generated text.

        Citation format: [Source: filename, Page/Chunk N, 'excerpt']

        Args:
            text: Generated text with citations.

        Returns:
            Tuple of (clean_text, list of Citation objects).
        """
        citations = []
        # Pattern: [Source: filename, Page/Chunk N, 'optional excerpt']
        pattern = r'\[Source:\s*(.+?),\s*(Page/Chunk\s*\d+(?:/\d+)?)(?:,\s*\'([^\']*)\')?\s*\]'

        def replace_citation(match):
            source_file = match.group(1).strip()
            page_chunk = match.group(2).strip()
            excerpt = match.group(3).strip() if match.group(3) else ""
            citation = Citation(
                source_file=source_file,
                page_chunk=page_chunk,
                excerpt=excerpt,
            )
            citations.append(citation)
            # Return a clean reference marker
            return f"[{citation.source_file}, {citation.page_chunk}]"

        clean_text = re.sub(pattern, replace_citation, text)
        return clean_text, citations

    def _extract_source_chunks(self, context: str) -> List[Dict[str, str]]:
        """Extract source chunk info from formatted context.

        Parses context lines like: [Source: filename, Page/Chunk N/M]
        to build citation info.

        Args:
            context: Formatted context string.

        Returns:
            List of dicts with source_file and text keys.
        """
        chunks = []
        pattern = r'\[Source:\s*(.+?),\s*(Page/Chunk\s*\d+(?:/\d+)?)\]\s*\n(.*?)(?=\n\n\[Source:|\Z)'
        matches = re.findall(pattern, context, re.DOTALL)
        for source_file, page_chunk, text in matches:
            chunks.append({
                "source_file": source_file.strip(),
                "page_chunk": page_chunk.strip(),
                "text": text.strip(),
            })
        return chunks

    def _create_fallback_citations(self, context: str) -> List[Citation]:
        """Create citations from context when LLM doesn't produce them.

        Args:
            context: Retrieved context with source markers.

        Returns:
            List of Citation objects.
        """
        sources = self._extract_source_chunks(context)
        citations = []
        for s in sources:
            excerpt = s["text"][:200] if s["text"] else ""
            citations.append(Citation(
                source_file=s["source_file"],
                page_chunk=s["page_chunk"],
                excerpt=excerpt,
            ))
        return citations

    def _inject_source_marks(self, answer: str, context: str) -> str:
        """Add source marks to answer paragraphs when the model didn't cite them.

        For each paragraph in the answer, finds the most relevant source chunk
        from context and appends a citation.

        Args:
            answer: Generated answer text.
            context: Retrieved context with source markers.

        Returns:
            Answer with source marks appended.
        """
        sources = self._extract_source_chunks(context)
        if not sources:
            return answer

        # Append all sources as a citations section
        lines = [answer.strip(), "", "---", "Sources:"]
        seen = set()
        for s in sources:
            key = s["source_file"]
            if key not in seen:
                seen.add(key)
                lines.append(f"- [Source: {s['source_file']}, {s['page_chunk']}]")
        return "\n".join(lines)

    def generate(
        self,
        query: str,
        context: str,
        chat_history: Optional[List[Dict[str, str]]] = None,
    ) -> GenerationResult:
        """Generate an answer with citations.

        Args:
            query: User query.
            context: Retrieved context with source markers.
            chat_history: Optional chat history for context.

        Returns:
            GenerationResult with answer and parsed citations.
        """
        prompt = self.build_prompt(query, context, chat_history)
        raw_answer = self.generate_with_llm(prompt)

        if not raw_answer:
            raw_answer = "I couldn't generate an answer. Please check the LLM configuration."

        clean_answer, citations = self.parse_citations(raw_answer)

        # Fallback: if no citations found, inject them from context sources
        if not citations:
            citations = self._create_fallback_citations(context)
            clean_answer = self._inject_source_marks(clean_answer, context)

        return GenerationResult(
            answer=clean_answer,
            citations=citations,
            context_used=context,
            query=query,
        )

    def generate_stream(
        self,
        query: str,
        context: str,
        chat_history: Optional[List[Dict[str, str]]] = None,
    ) -> Generator[str, None, None]:
        """Stream generated answer text.

        Args:
            query: User query.
            context: Retrieved context with source markers.
            chat_history: Optional chat history.

        Yields:
            Text chunks as they are generated.
        """
        prompt = self.build_prompt(query, context, chat_history)

        if self.use_local_llm:
            llm = self._get_local_llm()
            yield from llm.generate_stream(prompt)
        elif self.openrouter_api_key:
            yield self._generate_openrouter(prompt)
        else:
            llm = self._get_local_llm()
            yield from llm.generate_stream(prompt)


def create_generation_engine(config_file: Optional[str] = None) -> GenerationEngine:
    """Create a generation engine from configuration.

    Args:
        config_file: Path to config file.

    Returns:
        Configured GenerationEngine instance.
    """
    cfg = get_config(config_file)

    return GenerationEngine(
        use_local_llm=cfg.get("use_local_llm", True),
        llm_model_name=cfg.get("llm_model_name", "Qwen/Qwen2.5-1.5B-Instruct"),
        temperature=cfg.get("temperature", 0.7),
        max_new_tokens=cfg.get("max_new_tokens", 512),
        openrouter_api_key=os.environ.get("OPENROUTER_API_KEY", ""),
        openrouter_model=cfg.get("openrouter_model", "meta-llama/llama-3.2-3b-instruct:free"),
    )


def generate_answer_fn(engine: GenerationEngine):
    """Create a generate function for use in retrieval pipeline.

    Args:
        engine: GenerationEngine instance.

    Returns:
        Function with signature (prompt: str) -> str
    """
    def fn(prompt: str) -> str:
        return engine.generate_with_llm(prompt)
    return fn


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generation engine test")
    parser.add_argument("--query", type=str, default="What is artificial intelligence?")
    parser.add_argument("--test-citations", action="store_true",
                        help="Test citation parsing")
    parser.add_argument("--quick", action="store_true",
                        help="Skip LLM loading, test citation parser only")

    args = parser.parse_args()

    if args.test_citations or args.quick:
        print("=== Citation Parser Test ===")
        test_text = """Artificial Intelligence (AI) is a branch of computer science that aims to create intelligent machines [Source: sample_ai_overview.txt, Page/Chunk 1, 'AI is a branch of computer science']. Machine learning is a subset of AI that focuses on data-driven algorithms [Source: sample_ai_overview.txt, Page/Chunk 3]. Deep learning uses neural networks with multiple layers [Source: sample_science.docx, Page/Chunk 1]. """

        clean, citations = GenerationEngine().parse_citations(test_text)
        print(f"Clean text: {clean}")
        print(f"\nParsed citations ({len(citations)}):")
        for c in citations:
            print(f"  {c}")

    if not args.quick:
        print("\n=== Generation Engine Test ===")
        from retrieval import create_retrieval_pipeline

        # Build context
        pipeline = create_retrieval_pipeline()
        results, context = pipeline.retrieve_with_context(args.query, top_k=5)

        print(f"Retrieved {len(results)} chunks for context")
        print(f"Context length: {len(context)} chars")

        # Create generation engine
        engine = create_generation_engine()
        print(f"\nUsing local LLM: {engine.llm_model_name}")
        print(f"Generating answer... (this may take a while on CPU)")
        try:
            result = engine.generate(args.query, context)
            print(f"\n=== Answer ===")
            print(result.answer)

            if result.citations:
                print(f"\n=== Citations ({len(result.citations)}) ===")
                for c in result.citations:
                    print(f"  • {c.source_file} ({c.page_chunk})")
                    if c.excerpt:
                        print(f"    '{c.excerpt[:80]}...'")
                print()
            else:
                print("\n(No citations found in output)")
        except Exception as e:
            print(f"Generation failed: {e}")