"""Document loading and chunking.

Supports PDF, TXT and Markdown. Text is split into overlapping chunks that
respect paragraph/sentence boundaries where possible, and every chunk keeps
its source file name and page number so answers can cite where they came from.
"""
from __future__ import annotations

import hashlib
import io
import re
from dataclasses import asdict, dataclass

from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}


@dataclass
class Chunk:
    id: str
    text: str
    source: str
    page: int | None
    chunk_index: int

    def to_dict(self) -> dict:
        return asdict(self)


def _clean(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_pages(filename: str, data: bytes) -> list[tuple[int | None, str]]:
    """Return a list of (page_number, text) for a file's raw bytes."""
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type '{ext}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}")

    if ext == ".pdf":
        reader = PdfReader(io.BytesIO(data))
        pages = []
        for i, page in enumerate(reader.pages, start=1):
            text = _clean(page.extract_text() or "")
            if text:
                pages.append((i, text))
        return pages

    return [(None, _clean(data.decode("utf-8", errors="ignore")))]


def split_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    """Split text into chunks of ~chunk_size characters with overlap.

    Prefers to break on paragraph, then sentence, then word boundaries.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            window = text[start:end]
            # Look for the best natural break in the second half of the window
            for sep in ("\n\n", ". ", "\n", " "):
                cut = window.rfind(sep, chunk_size // 2)
                if cut != -1:
                    end = start + cut + len(sep)
                    break
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return chunks


def chunk_document(filename: str, data: bytes, chunk_size: int = 800, overlap: int = 150) -> list[Chunk]:
    chunks: list[Chunk] = []
    idx = 0
    for page, text in load_pages(filename, data):
        for piece in split_text(text, chunk_size, overlap):
            digest = hashlib.sha1(f"{filename}|{page}|{idx}|{piece}".encode()).hexdigest()[:16]
            chunks.append(Chunk(id=digest, text=piece, source=filename, page=page, chunk_index=idx))
            idx += 1
    return chunks
