import pytest

from app.ingest import chunk_document, load_pages, split_text


def test_short_text_is_single_chunk():
    assert split_text("Hello world.", chunk_size=100, overlap=10) == ["Hello world."]


def test_empty_text_returns_no_chunks():
    assert split_text("   ", 100, 10) == []


def test_long_text_is_split_with_size_limit():
    text = " ".join(f"Sentence number {i} is here." for i in range(200))
    chunks = split_text(text, chunk_size=300, overlap=50)
    assert len(chunks) > 1
    assert all(len(c) <= 300 for c in chunks)


def test_chunks_overlap():
    text = " ".join(f"word{i}" for i in range(500))
    chunks = split_text(text, chunk_size=200, overlap=60)
    # the start of chunk 2 should appear at the end of chunk 1
    assert chunks[1].split()[0] in chunks[0]


def test_invalid_overlap_raises():
    with pytest.raises(ValueError):
        split_text("abc", chunk_size=100, overlap=100)


def test_unsupported_extension():
    with pytest.raises(ValueError):
        load_pages("image.png", b"...")


def test_chunk_document_metadata():
    chunks = chunk_document("notes.md", b"# Title\n\nSome useful content about RAG systems.")
    assert len(chunks) == 1
    assert chunks[0].source == "notes.md"
    assert chunks[0].page is None
    assert len(chunks[0].id) == 16
