import pytest


@pytest.fixture(autouse=True)
def offline_env(monkeypatch, tmp_path):
    """Run every test offline with a fresh, temporary index."""
    monkeypatch.setenv("LLM_PROVIDER", "extractive")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "local")
    monkeypatch.setenv("INDEX_DIR", str(tmp_path / "index"))
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
