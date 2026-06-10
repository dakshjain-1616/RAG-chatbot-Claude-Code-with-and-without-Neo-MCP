"""RAG generation chain: query transforms + Claude generation + citation formatting."""
from __future__ import annotations

import os
from typing import TYPE_CHECKING, Iterator

import anthropic

if TYPE_CHECKING:
    from src.retrieval.retriever import HybridRetriever

_SYSTEM_PROMPT = """\
You are a knowledgeable assistant that answers questions using retrieved document context.

Rules:
1. Base your answer solely on the provided context. Do not hallucinate.
2. Cite sources inline using the format [Source N] where N is the source number.
3. If the context is insufficient, say so clearly.
4. Be concise and accurate. Prefer bullet points for lists.
5. After your answer, output a "## Sources" section listing each cited source.
"""

_RAG_TEMPLATE = """\
## Retrieved Context

{context}

---

## Question
{question}

Answer using only the context above. Include inline citations like [Source 1], [Source 2], etc.
After your answer, include a ## Sources section.
"""


def _build_context(hits: list[dict]) -> tuple[str, list[dict]]:
    """Format retrieved chunks into numbered context + citation map."""
    citations = []
    parts = []
    for i, hit in enumerate(hits, 1):
        src = hit.get("source", "unknown")
        chunk_idx = hit.get("chunk_index", 0)
        page = hit.get("metadata", {}).get("page")
        label = f"Source {i}: {_short_name(src)}"
        if page:
            label += f" (page {page})"
        parts.append(f"[{label}]\n{hit['text'].strip()}")
        citations.append({
            "number": i,
            "source": src,
            "chunk_index": chunk_idx,
            "page": page,
            "label": label,
        })
    return "\n\n".join(parts), citations


def _short_name(path: str) -> str:
    import os
    return os.path.basename(path)


class RAGChain:
    def __init__(
        self,
        retriever: "HybridRetriever",
        model: str = "claude-opus-4-8",
        max_tokens: int = 4096,
        use_hyde: bool = False,
        use_multi_query: bool = False,
        num_variants: int = 3,
    ):
        self.retriever = retriever
        self.model = model
        self.max_tokens = max_tokens
        self.use_hyde = use_hyde
        self.use_multi_query = use_multi_query
        self.num_variants = num_variants
        self._client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

    # ── Query transformations ─────────────────────────────────────────────────

    def _rewrite_query(self, query: str) -> str:
        """Rewrite query for better retrieval recall."""
        resp = self._client.messages.create(
            model=self.model,
            max_tokens=256,
            messages=[{
                "role": "user",
                "content": (
                    f"Rewrite this question to improve document retrieval. "
                    f"Make it more specific and include relevant synonyms. "
                    f"Return only the rewritten question, nothing else.\n\nQuestion: {query}"
                ),
            }],
        )
        return resp.content[0].text.strip()

    def _generate_hypothetical_doc(self, query: str) -> str:
        """HyDE: generate a short hypothetical answer to use as the retrieval query."""
        resp = self._client.messages.create(
            model=self.model,
            max_tokens=256,
            messages=[{
                "role": "user",
                "content": (
                    f"Write a short factual paragraph that would perfectly answer: '{query}'. "
                    f"Be specific and dense. Do not hedge. Just write the answer paragraph."
                ),
            }],
        )
        return resp.content[0].text.strip()

    def _generate_query_variants(self, query: str) -> list[str]:
        """Generate N alternative phrasings of the query."""
        resp = self._client.messages.create(
            model=self.model,
            max_tokens=512,
            messages=[{
                "role": "user",
                "content": (
                    f"Generate {self.num_variants} different phrasings of this question for document retrieval. "
                    f"Each should approach the topic from a slightly different angle. "
                    f"Return one per line, no numbering or bullets.\n\nQuestion: {query}"
                ),
            }],
        )
        lines = resp.content[0].text.strip().split("\n")
        return [l.strip() for l in lines if l.strip()][:self.num_variants]

    # ── Retrieval ─────────────────────────────────────────────────────────────

    def _retrieve(self, query: str) -> list[dict]:
        from src.retrieval.retriever import multi_query_retrieve

        if self.use_multi_query:
            variants = self._generate_query_variants(query)
            return multi_query_retrieve([query] + variants, self.retriever)

        if self.use_hyde:
            hypo_doc = self._generate_hypothetical_doc(query)
            return self.retriever.retrieve(hypo_doc)

        return self.retriever.retrieve(query)

    # ── Generation ────────────────────────────────────────────────────────────

    def stream(self, query: str) -> Iterator[str]:
        """Stream response tokens. Yields text chunks. Returns citations separately via `last_citations`."""
        hits = self._retrieve(query)
        context, citations = _build_context(hits)
        self.last_hits = hits
        self.last_citations = citations

        prompt = _RAG_TEMPLATE.format(context=context, question=query)

        with self._client.messages.stream(
            model=self.model,
            max_tokens=self.max_tokens,
            system=_SYSTEM_PROMPT,
            thinking={"type": "adaptive"},
            messages=[{"role": "user", "content": prompt}],
        ) as stream:
            for text in stream.text_stream:
                yield text

    def invoke(self, query: str) -> dict:
        """Return full response dict with answer and citations."""
        hits = self._retrieve(query)
        context, citations = _build_context(hits)

        prompt = _RAG_TEMPLATE.format(context=context, question=query)
        resp = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=_SYSTEM_PROMPT,
            thinking={"type": "adaptive"},
            messages=[{"role": "user", "content": prompt}],
        )
        answer = "".join(
            b.text for b in resp.content if hasattr(b, "text")
        )
        return {
            "answer": answer,
            "citations": citations,
            "context_chunks": hits,
            "query": query,
        }
