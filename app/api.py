"""FastAPI REST service for DocuMind.

Run:  uvicorn app.api:app --reload
Docs: http://localhost:8000/docs
"""
from __future__ import annotations

import logging
from functools import lru_cache

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.ingest import SUPPORTED_EXTENSIONS
from app.rag import RAGPipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

app = FastAPI(
    title="DocuMind API",
    description="Retrieval-Augmented Generation (RAG) assistant that answers questions "
    "from your documents with citations.",
    version="1.0.0",
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@lru_cache
def get_pipeline() -> RAGPipeline:
    return RAGPipeline()


class HistoryTurn(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    top_k: int | None = Field(default=None, ge=1, le=10)
    source: str | None = Field(default=None, description="Restrict search to one document")
    history: list[HistoryTurn] = Field(default_factory=list)


class SourceOut(BaseModel):
    id: int
    source: str
    page: int | None
    score: float
    snippet: str


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceOut]
    latency_ms: int
    model: str


@app.get("/health")
def health(pipeline: RAGPipeline = Depends(get_pipeline)):
    return {
        "status": "ok",
        "llm": pipeline.llm.name,
        "embedder": pipeline.embedder.name,
        "chunks_indexed": len(pipeline.store),
    }


@app.post("/documents", status_code=201)
async def upload_document(file: UploadFile = File(...), pipeline: RAGPipeline = Depends(get_pipeline)):
    name = file.filename or "upload"
    ext = "." + name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(415, f"Unsupported file type. Allowed: {sorted(SUPPORTED_EXTENSIONS)}")
    data = await file.read()
    if len(data) > pipeline.settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(413, f"File larger than {pipeline.settings.max_upload_mb} MB")
    try:
        return pipeline.ingest(name, data)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/documents")
def list_documents(pipeline: RAGPipeline = Depends(get_pipeline)):
    return [{"filename": k, "chunks": v} for k, v in sorted(pipeline.store.sources().items())]


@app.delete("/documents/{filename}")
def delete_document(filename: str, pipeline: RAGPipeline = Depends(get_pipeline)):
    removed = pipeline.store.delete_source(filename)
    if not removed:
        raise HTTPException(404, "Document not found")
    return {"filename": filename, "chunks_removed": removed}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest, pipeline: RAGPipeline = Depends(get_pipeline)):
    if len(pipeline.store) == 0:
        raise HTTPException(400, "No documents indexed yet. Upload a document first.")
    try:
        result = pipeline.ask(req.question, req.top_k, req.source, [h.model_dump() for h in req.history])
    except Exception as exc:  # surface provider errors (quota, network) cleanly
        logging.exception("Answer generation failed")
        raise HTTPException(502, f"Answer generation failed: {exc}") from exc
    return AskResponse(**result.__dict__)
