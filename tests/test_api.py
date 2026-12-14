from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api import app, get_pipeline

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample_docs" / "company_leave_policy.md"


@pytest.fixture
def client():
    get_pipeline.cache_clear()  # fresh pipeline using the temp index from conftest
    with TestClient(app) as c:
        yield c
    get_pipeline.cache_clear()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert r.json()["llm"] == "extractive"


def test_ask_without_documents(client):
    r = client.post("/ask", json={"question": "What is the leave policy?"})
    assert r.status_code == 400


def test_upload_rejects_bad_type(client):
    r = client.post("/documents", files={"file": ("photo.png", b"123")})
    assert r.status_code == 415


def test_full_flow(client):
    r = client.post("/documents", files={"file": (SAMPLE.name, SAMPLE.read_bytes())})
    assert r.status_code == 201
    assert r.json()["chunks"] > 0

    assert client.get("/documents").json()[0]["filename"] == SAMPLE.name

    r = client.post("/ask", json={"question": "How many days of paid sick leave do employees get?"})
    body = r.json()
    assert r.status_code == 200
    assert "12 days" in body["answer"]
    assert body["sources"][0]["source"] == SAMPLE.name

    assert client.delete(f"/documents/{SAMPLE.name}").status_code == 200
    assert client.get("/documents").json() == []


def test_reupload_replaces_document(client):
    for _ in range(2):
        client.post("/documents", files={"file": (SAMPLE.name, SAMPLE.read_bytes())})
    docs = client.get("/documents").json()
    assert len(docs) == 1


def test_validation_error_for_short_question(client):
    assert client.post("/ask", json={"question": "hi"}).status_code == 422
