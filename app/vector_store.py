"""A small, dependency-free vector store with disk persistence.

Vectors are L2-normalised, so cosine similarity is a dot product. For a few
thousand chunks this brute-force search is fast (milliseconds); the interface
is deliberately simple so it can be swapped for FAISS / Chroma / pgvector.
"""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.ingest import Chunk


@dataclass
class SearchResult:
    chunk: Chunk
    score: float


class VectorStore:
    def __init__(self, path: Path | None = None, embedder_name: str = ""):
        self.path = Path(path) if path else None
        self.embedder_name = embedder_name
        self._chunks: list[Chunk] = []
        self._vectors: np.ndarray | None = None
        self._lock = threading.Lock()
        if self.path:
            self._load()

    # ---------- persistence ----------
    def _files(self) -> tuple[Path, Path]:
        assert self.path is not None
        return self.path / "chunks.json", self.path / "vectors.npy"

    def _load(self) -> None:
        meta_file, vec_file = self._files()
        if not (meta_file.exists() and vec_file.exists()):
            return
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        if meta.get("embedder") != self.embedder_name:
            # Index was built with a different embedding model -> unusable, start fresh.
            return
        self._chunks = [Chunk(**c) for c in meta["chunks"]]
        self._vectors = np.load(vec_file)

    def _save(self) -> None:
        if not self.path:
            return
        self.path.mkdir(parents=True, exist_ok=True)
        meta_file, vec_file = self._files()
        meta = {"embedder": self.embedder_name, "chunks": [c.to_dict() for c in self._chunks]}
        meta_file.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        if self._vectors is not None:
            np.save(vec_file, self._vectors)
        elif vec_file.exists():
            vec_file.unlink()

    # ---------- operations ----------
    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> int:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        if not chunks:
            return 0
        with self._lock:
            existing = {c.id for c in self._chunks}
            keep = [i for i, c in enumerate(chunks) if c.id not in existing]
            if not keep:
                return 0
            new_vecs = vectors[keep].astype(np.float32)
            self._chunks.extend(chunks[i] for i in keep)
            self._vectors = new_vecs if self._vectors is None else np.vstack([self._vectors, new_vecs])
            self._save()
            return len(keep)

    def search(self, query_vector: np.ndarray, top_k: int = 4, source: str | None = None) -> list[SearchResult]:
        with self._lock:
            if self._vectors is None or not self._chunks:
                return []
            scores = self._vectors @ query_vector.astype(np.float32).ravel()
            order = np.argsort(-scores)
            results = []
            for i in order:
                chunk = self._chunks[i]
                if source and chunk.source != source:
                    continue
                results.append(SearchResult(chunk=chunk, score=float(scores[i])))
                if len(results) >= top_k:
                    break
            return results

    def delete_source(self, source: str) -> int:
        with self._lock:
            keep = [i for i, c in enumerate(self._chunks) if c.source != source]
            removed = len(self._chunks) - len(keep)
            if removed:
                self._chunks = [self._chunks[i] for i in keep]
                self._vectors = self._vectors[keep] if keep else None
                self._save()
            return removed

    def sources(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for c in self._chunks:
            counts[c.source] = counts.get(c.source, 0) + 1
        return counts

    def __len__(self) -> int:
        return len(self._chunks)
