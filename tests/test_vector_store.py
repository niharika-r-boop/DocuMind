import numpy as np

from app.embeddings import LocalEmbedder
from app.ingest import Chunk
from app.vector_store import VectorStore


def _chunks(texts, source="doc.txt"):
    return [Chunk(id=f"{source}-{i}", text=t, source=source, page=None, chunk_index=i) for i, t in enumerate(texts)]


def test_search_returns_most_similar_first():
    emb = LocalEmbedder()
    texts = ["Python is a programming language", "Bananas are yellow fruit", "Docker containers package apps"]
    store = VectorStore(embedder_name=emb.name)
    store.add(_chunks(texts), emb.embed(texts))
    results = store.search(emb.embed(["which fruit is yellow"])[0], top_k=2)
    assert results[0].chunk.text == "Bananas are yellow fruit"


def test_duplicates_are_not_added_twice():
    emb = LocalEmbedder()
    chunks = _chunks(["a b c d"])
    store = VectorStore(embedder_name=emb.name)
    assert store.add(chunks, emb.embed(["a b c d"])) == 1
    assert store.add(chunks, emb.embed(["a b c d"])) == 0
    assert len(store) == 1


def test_persistence_and_delete(tmp_path):
    emb = LocalEmbedder()
    store = VectorStore(tmp_path, embedder_name=emb.name)
    store.add(_chunks(["alpha text", "beta text"], "one.txt"), emb.embed(["alpha text", "beta text"]))
    store.add(_chunks(["gamma text"], "two.txt"), emb.embed(["gamma text"]))

    reloaded = VectorStore(tmp_path, embedder_name=emb.name)
    assert reloaded.sources() == {"one.txt": 2, "two.txt": 1}

    assert reloaded.delete_source("one.txt") == 2
    assert VectorStore(tmp_path, embedder_name=emb.name).sources() == {"two.txt": 1}


def test_index_from_other_embedder_is_ignored(tmp_path):
    store = VectorStore(tmp_path, embedder_name="model-a")
    store.add(_chunks(["x y z"]), np.ones((1, 4), dtype=np.float32))
    assert len(VectorStore(tmp_path, embedder_name="model-b")) == 0


def test_source_filter():
    emb = LocalEmbedder()
    store = VectorStore(embedder_name=emb.name)
    store.add(_chunks(["cats and dogs"], "pets.txt"), emb.embed(["cats and dogs"]))
    store.add(_chunks(["cats in history"], "history.txt"), emb.embed(["cats in history"]))
    results = store.search(emb.embed(["cats"])[0], top_k=5, source="history.txt")
    assert [r.chunk.source for r in results] == ["history.txt"]
