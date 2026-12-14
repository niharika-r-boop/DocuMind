"""Embedding providers.

* LocalEmbedder  - offline, uses scikit-learn's HashingVectorizer (no API key,
                   no model download). Good for development, CI and demos.
* GeminiEmbedder - semantic embeddings from Google's Gemini API.
"""
from __future__ import annotations

from typing import Protocol

import numpy as np

from app.config import Settings


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> np.ndarray: ...


def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


class LocalEmbedder:
    """Stateless lexical embedder (word uni+bi-grams, hashed into a fixed space)."""

    name = "local-hashing"

    def __init__(self, n_features: int = 2**15):
        from sklearn.feature_extraction.text import HashingVectorizer

        self._vectorizer = HashingVectorizer(
            n_features=n_features,
            ngram_range=(1, 2),
            stop_words="english",
            alternate_sign=False,
            norm=None,
        )

    def embed(self, texts: list[str]) -> np.ndarray:
        matrix = self._vectorizer.transform(texts)
        # sub-linear term frequency dampens very repetitive words
        matrix.data = 1.0 + np.log(matrix.data)
        return _normalize(matrix.toarray().astype(np.float32))


class GeminiEmbedder:
    name = "gemini"

    def __init__(self, api_key: str, model: str, batch_size: int = 50):
        from google import genai  # imported lazily so the package stays optional

        self._client = genai.Client(api_key=api_key)
        self._model = model
        self._batch_size = batch_size
        self.name = f"gemini:{model}"

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self._batch_size):
            batch = texts[i : i + self._batch_size]
            result = self._client.models.embed_content(model=self._model, contents=batch)
            vectors.extend(e.values for e in result.embeddings)
        return _normalize(np.asarray(vectors, dtype=np.float32))


def build_embedder(settings: Settings) -> Embedder:
    if settings.use_gemini_embeddings:
        return GeminiEmbedder(settings.gemini_api_key, settings.gemini_embed_model)
    return LocalEmbedder()
