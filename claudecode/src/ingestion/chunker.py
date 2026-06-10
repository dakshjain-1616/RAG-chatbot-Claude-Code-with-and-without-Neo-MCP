"""Chunking strategies: recursive text splitting + semantic chunking."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.ingestion.loaders import Document


@dataclass
class Chunk:
    text: str
    source: str
    chunk_id: str
    chunk_index: int
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "source": self.source,
            "chunk_id": self.chunk_id,
            "chunk_index": self.chunk_index,
            **self.metadata,
        }


class RecursiveTextSplitter:
    """Splits text recursively by a priority list of separators, respecting chunk_size."""

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
        min_chunk_size: int = 100,
        separators: list[str] | None = None,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size
        self.separators = separators or ["\n\n", "\n", ". ", "! ", "? ", " ", ""]

    def split_text(self, text: str) -> list[str]:
        return self._split(text, self.separators)

    def _split(self, text: str, separators: list[str]) -> list[str]:
        if len(text) <= self.chunk_size:
            return [text] if len(text) >= self.min_chunk_size else []

        sep = separators[0] if separators else ""
        splits = text.split(sep) if sep else list(text)

        chunks: list[str] = []
        current = ""

        for part in splits:
            candidate = current + (sep if current else "") + part
            if len(candidate) <= self.chunk_size:
                current = candidate
            else:
                if current and len(current) >= self.min_chunk_size:
                    chunks.append(current)
                # Part too big — recurse with next separator
                if len(part) > self.chunk_size and len(separators) > 1:
                    sub_chunks = self._split(part, separators[1:])
                    if sub_chunks:
                        # Carry overlap from last sub-chunk
                        overlap_text = sub_chunks[-1][-self.chunk_overlap:] if self.chunk_overlap else ""
                        chunks.extend(sub_chunks)
                        current = overlap_text
                    else:
                        current = ""
                else:
                    current = part
        if current and len(current) >= self.min_chunk_size:
            chunks.append(current)

        return self._apply_overlap(chunks)

    def _apply_overlap(self, chunks: list[str]) -> list[str]:
        if self.chunk_overlap <= 0 or len(chunks) <= 1:
            return chunks
        result = [chunks[0]]
        for i in range(1, len(chunks)):
            # Prepend tail of previous chunk
            tail = chunks[i - 1][-self.chunk_overlap:]
            merged = tail + " " + chunks[i] if not chunks[i].startswith(tail) else chunks[i]
            result.append(merged)
        return result


class SemanticChunker:
    """Groups sentences into semantically coherent chunks using embedding similarity."""

    def __init__(self, embedder, breakpoint_threshold: float = 0.7, max_chunk_size: int = 1024):
        self.embedder = embedder
        self.breakpoint_threshold = breakpoint_threshold
        self.max_chunk_size = max_chunk_size

    def split_text(self, text: str) -> list[str]:
        import numpy as np

        sentences = self._sentence_split(text)
        if len(sentences) <= 2:
            return sentences

        embeddings = self.embedder.embed_batch(sentences)
        similarities = []
        for i in range(len(embeddings) - 1):
            a, b = embeddings[i], embeddings[i + 1]
            sim = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
            similarities.append(sim)

        chunks: list[str] = []
        current: list[str] = [sentences[0]]

        for i, sim in enumerate(similarities):
            if sim < self.breakpoint_threshold or len(" ".join(current)) > self.max_chunk_size:
                chunks.append(" ".join(current))
                current = []
            current.append(sentences[i + 1])

        if current:
            chunks.append(" ".join(current))
        return chunks

    @staticmethod
    def _sentence_split(text: str) -> list[str]:
        sentences = re.split(r"(?<=[.!?])\s+", text.strip())
        return [s.strip() for s in sentences if s.strip()]


def chunk_document(
    doc: "Document",
    chunk_size: int = 512,
    chunk_overlap: int = 64,
    min_chunk_size: int = 100,
    splitter: str = "recursive",
    embedder=None,
) -> list[Chunk]:
    import hashlib

    source_name = doc.source
    splitter_obj = RecursiveTextSplitter(chunk_size, chunk_overlap, min_chunk_size)

    if splitter == "semantic" and embedder is not None:
        semantic = SemanticChunker(embedder)
        texts = semantic.split_text(doc.content)
    else:
        texts = splitter_obj.split_text(doc.content)

    chunks = []
    for i, text in enumerate(texts):
        chunk_id = hashlib.sha256(f"{source_name}:{i}:{text[:64]}".encode()).hexdigest()[:16]
        chunks.append(
            Chunk(
                text=text,
                source=source_name,
                chunk_id=chunk_id,
                chunk_index=i,
                metadata=dict(doc.metadata),
            )
        )
    return chunks


def chunk_documents(
    docs: list["Document"],
    chunk_size: int = 512,
    chunk_overlap: int = 64,
    min_chunk_size: int = 100,
    splitter: str = "recursive",
    embedder=None,
) -> list[Chunk]:
    all_chunks: list[Chunk] = []
    for doc in docs:
        all_chunks.extend(
            chunk_document(doc, chunk_size, chunk_overlap, min_chunk_size, splitter, embedder)
        )
    return all_chunks
