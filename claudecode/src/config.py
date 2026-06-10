"""Central configuration for the RAG system."""
import os
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
DOCUMENTS_DIR = BASE_DIR / "documents"

DATA_DIR.mkdir(exist_ok=True)
DOCUMENTS_DIR.mkdir(exist_ok=True)


@dataclass
class ChunkConfig:
    chunk_size: int = 512
    chunk_overlap: int = 64
    min_chunk_size: int = 100
    separators: list = field(default_factory=lambda: ["\n\n", "\n", ". ", " ", ""])


@dataclass
class RetrievalConfig:
    top_k: int = 6
    bm25_weight: float = 0.3
    dense_weight: float = 0.7
    rerank: bool = True
    rerank_top_k: int = 3
    use_hyde: bool = False
    use_multi_query: bool = False
    num_query_variants: int = 3


@dataclass
class GenerationConfig:
    model: str = "claude-opus-4-8"
    max_tokens: int = 4096
    temperature: float = 1.0
    stream: bool = True
    citation_style: str = "inline"   # "inline" | "footnote"


@dataclass
class EvaluationConfig:
    model: str = "claude-opus-4-8"
    metrics: list = field(default_factory=lambda: [
        "faithfulness", "answer_relevance", "context_recall"
    ])


@dataclass
class RAGConfig:
    chunking: ChunkConfig = field(default_factory=ChunkConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    collection_name: str = "rag_documents"
    chroma_path: str = str(DATA_DIR / "chroma")
    bm25_path: str = str(DATA_DIR / "bm25_index.pkl")
    log_path: str = str(DATA_DIR / "retrieval_log.jsonl")


def get_config() -> RAGConfig:
    return RAGConfig()
