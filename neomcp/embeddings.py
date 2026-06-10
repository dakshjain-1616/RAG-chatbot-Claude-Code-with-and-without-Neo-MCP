"""Embedding model wrapper for the RAG chatbot system.

Uses sentence-transformers models to generate dense vector embeddings
for text chunks.
"""

import os
from typing import List, Optional

import numpy as np
from sentence_transformers import SentenceTransformer


class EmbeddingModel:
    """Wrapper around sentence-transformers for generating embeddings."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", device: str = "cpu"):
        """Initialize the embedding model.

        Args:
            model_name: Name of the sentence-transformers model to use.
            device: Device to run on ('cpu' or 'cuda').
        """
        self.model_name = model_name
        self.device = device
        self._model: Optional[SentenceTransformer] = None

    @property
    def model(self) -> SentenceTransformer:
        """Lazy-load the model."""
        if self._model is None:
            print(f"Loading embedding model: {self.model_name}")
            self._model = SentenceTransformer(
                self.model_name,
                device=self.device
            )
        return self._model

    @property
    def embedding_dim(self) -> int:
        """Get the embedding dimension."""
        return self.model.get_sentence_embedding_dimension()

    def encode(self, texts: List[str], show_progress: bool = False,
               batch_size: int = 32, normalize_embeddings: bool = True) -> np.ndarray:
        """Encode a list of texts into embeddings.

        Args:
            texts: List of text strings to encode.
            show_progress: Whether to show a progress bar.
            batch_size: Batch size for encoding.
            normalize_embeddings: Whether to L2-normalize embeddings.

        Returns:
            numpy array of shape (len(texts), embedding_dim)
        """
        if not texts:
            return np.array([], dtype=np.float32)

        embeddings = self.model.encode(
            texts,
            show_progress_bar=show_progress,
            batch_size=batch_size,
            normalize_embeddings=normalize_embeddings,
        )
        return embeddings

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a single query string.

        Args:
            query: Query string.

        Returns:
            numpy array of shape (embedding_dim,)
        """
        return self.encode([query], normalize_embeddings=True)[0]

    def __repr__(self) -> str:
        return f"EmbeddingModel(model={self.model_name}, dim={self.embedding_dim})"