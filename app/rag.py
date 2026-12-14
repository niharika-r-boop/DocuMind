"""The Retrieval-Augmented Generation pipeline: ingest -> embed -> retrieve -> generate."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass

from app.config import Settings, get_settings
from app.embeddings import Embedder, build_embedder
from app.ingest import chunk_document
from app.llm import LLM, ExtractiveLLM, build_llm
from app.vector_store import VectorStore

logger = logging.getLogger("documind")

# Offline (extractive) mode drops chunks below this similarity. With a real LLM every retrieved
# chunk is kept: broad questions like "what is her experience?" share few exact words with the
# text, so a score cut-off would throw away parts of the answer. The LLM is told to say
# "not found" when the context does not help.
MIN_RELEVANCE = 0.05


@dataclass
class Answer:
    answer: str
    sources: list[dict]
    latency_ms: int
    model: str


class RAGPipeline:
    def __init__(self, settings: Settings | None = None, embedder: Embedder | None = None,
                 llm: LLM | None = None, store: VectorStore | None = None):
        self.settings = settings or get_settings()
        self.embedder = embedder or build_embedder(self.settings)
        self.llm = llm or build_llm(self.settings)
        self.store = store or VectorStore(self.settings.index_dir, embedder_name=self.embedder.name)

    def ingest(self, filename: str, data: bytes) -> dict:
        chunks = chunk_document(filename, data, self.settings.chunk_size, self.settings.chunk_overlap)
        if not chunks:
            raise ValueError(f"No extractable text found in '{filename}'.")
        # Re-uploading a file replaces its previous version.
        self.store.delete_source(filename)
        vectors = self.embedder.embed([c.text for c in chunks])
        added = self.store.add(chunks, vectors)
        logger.info("Indexed %s: %d chunks", filename, added)
        return {"filename": filename, "chunks": added}

    def ask(self, question: str, top_k: int | None = None, source: str | None = None,
            history: list[dict] | None = None) -> Answer:
        start = time.perf_counter()
        query_vec = self.embedder.embed([question])[0]
        results = self.store.search(query_vec, top_k or self.settings.top_k, source=source)
        min_score = MIN_RELEVANCE if isinstance(self.llm, ExtractiveLLM) else 0.0
        results = [r for r in results if r.score >= min_score]
        # Present chunks in their original document order so the context reads naturally
        results.sort(key=lambda r: (r.chunk.source, r.chunk.chunk_index))

        model = self.llm.name
        if not results:
            text = "I couldn't find this in the uploaded documents."
        else:
            try:
                text = self.llm.generate(question, results, history)
                model = self.llm.name
            except Exception as exc:  # LLM unavailable -> still return the best matching passages
                logger.warning("LLM failed (%s); using extractive fallback", exc)
                reason = str(exc).replace("\n", " ")[:160]
                note = f"_(Gemini was unavailable: {reason}. Showing matching passages instead.)_"
                text = ExtractiveLLM().generate(question, results, history) + "\n\n" + note
                model = "extractive-fallback"

        sources = [
            {"id": i, "source": r.chunk.source, "page": r.chunk.page,
             "score": round(r.score, 4), "snippet": r.chunk.text[:300]}
            for i, r in enumerate(results, start=1)
        ]
        latency = int((time.perf_counter() - start) * 1000)
        logger.info("Answered in %d ms using %d chunks", latency, len(results))
        return Answer(answer=text, sources=sources, latency_ms=latency, model=model)
