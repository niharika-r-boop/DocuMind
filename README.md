# 📄 DocuMind — RAG-Powered Document Q&A Assistant

[![CI](https://github.com/<your-username>/documind/actions/workflows/ci.yml/badge.svg)](https://github.com/<your-username>/documind/actions)
![Python](https://img.shields.io/badge/Python-3.11-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688)
![Gemini](https://img.shields.io/badge/LLM-Google%20Gemini-orange)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED)
![License](https://img.shields.io/badge/license-MIT-green)

DocuMind lets you **upload PDFs, text or Markdown files and ask questions about them in plain English**.
It uses **Retrieval-Augmented Generation (RAG)**: it finds the most relevant passages in your documents
and has a Large Language Model (Google Gemini) answer *only* from those passages, **with citations**
(file name + page number), which keeps answers accurate and reduces hallucination.

> Use cases: HR policy assistant, internal knowledge-base search, legal/contract Q&A, research paper Q&A.

---

## ✨ Features

- 📤 **Multi-format ingestion** — PDF, TXT and Markdown, with page-level metadata
- ✂️ **Smart chunking** — overlapping chunks that break on paragraph/sentence boundaries
- 🔍 **Semantic search** — vector embeddings + cosine similarity, top-k retrieval, per-document filtering
- 🤖 **Grounded answers with citations** — prompt-engineered Gemini LLM answers only from retrieved context
- 💬 **Conversational memory** — follow-up questions use recent chat history
- 🔌 **Pluggable providers** — swap LLM / embedding model via config; **offline mode** works with no API key
- ⚡ **REST API** — FastAPI with auto-generated Swagger docs, input validation and error handling
- 🖥️ **Chat UI** — Streamlit interface with document management and source previews
- 📊 **Evaluation suite** — Hit@k, MRR and answer-recall metrics on a labelled Q&A set
- 🐳 **Production-ready** — Docker + Docker Compose, non-root container, health checks
- ✅ **CI/CD** — GitHub Actions runs linting, 18 unit/integration tests, evaluation and Docker build on every push

---

## 🏗️ Architecture

```mermaid
flowchart LR
    U[User] -->|upload / ask| UI[Streamlit UI]
    UI -->|HTTP| API[FastAPI service]
    subgraph Ingestion
        API --> L[Loader: PDF/TXT/MD] --> C[Chunker] --> E1[Embedder]
        E1 --> VS[(Vector Store)]
    end
    subgraph Query
        API --> E2[Embed question] --> R[Top-k retrieval]
        VS --> R --> P[Prompt + context] --> LLM[Gemini LLM]
        LLM --> A[Answer + citations]
    end
    A --> UI
```

| Layer | Technology |
|---|---|
| LLM | Google Gemini (`gemini-2.5-flash`) via `google-genai` SDK |
| Embeddings | Gemini embeddings, or local scikit-learn hashing embeddings (offline) |
| Vector store | NumPy cosine-similarity index persisted to disk (swappable for FAISS / Chroma / pgvector) |
| Backend | FastAPI, Pydantic, Uvicorn |
| Frontend | Streamlit |
| Document parsing | pypdf |
| DevOps | Docker, Docker Compose, GitHub Actions, Ruff, Pytest |

---

## 🚀 Quick start

### 1. Clone and configure
```bash
git clone https://github.com/<your-username>/documind.git
cd documind
cp .env.example .env          # Windows: copy .env.example .env
```
Get a free Gemini API key at **https://aistudio.google.com/apikey** and paste it into `.env`:
```
GEMINI_API_KEY=your_key_here
```
> No key? Set `LLM_PROVIDER=extractive` — the app still runs fully offline.

### 2a. Run with Docker (recommended)
```bash
docker compose up --build
```
- Chat UI → http://localhost:8501
- API docs (Swagger) → http://localhost:8000/docs

### 2b. Run locally without Docker
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

uvicorn app.api:app --reload                 # terminal 1 → API on :8000
streamlit run ui/streamlit_app.py            # terminal 2 → UI on :8501
```
Try it with the sample files in `data/sample_docs/`.

---

## 🔌 API

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Service status, active models, indexed chunk count |
| `POST` | `/documents` | Upload and index a file (multipart `file`) |
| `GET` | `/documents` | List indexed documents |
| `DELETE` | `/documents/{filename}` | Remove a document from the index |
| `POST` | `/ask` | Ask a question → answer, sources, latency |

```bash
curl -F "file=@data/sample_docs/company_leave_policy.md" http://localhost:8000/documents

curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "How many days of sick leave do I get?", "top_k": 4}'
```
```json
{
  "answer": "Employees receive 12 days of paid sick leave per year [1].",
  "sources": [{"id": 1, "source": "company_leave_policy.md", "page": null, "score": 0.41, "snippet": "..."}],
  "latency_ms": 820,
  "model": "gemini:gemini-2.5-flash"
}
```

---

## 📊 Evaluation

```bash
python -m eval.evaluate --docs data/sample_docs --qa eval/sample_qa.json
```
Measures **Hit@k** (correct document retrieved), **MRR** (rank of the first correct chunk),
**answer keyword recall** and average latency on a labelled question set.
Offline baseline (local embeddings, extractive answers): **Hit@4 = 0.90, MRR = 0.90**.
Add your own questions to `eval/sample_qa.json` to benchmark other models or chunk sizes.

---

## 🧪 Tests

```bash
pytest -q        # 18 tests: chunking, vector store, persistence, API end-to-end
ruff check .     # linting
```

---

## 📁 Project structure

```
documind/
├── app/
│   ├── api.py            # FastAPI routes
│   ├── rag.py            # RAG pipeline (ingest → retrieve → generate)
│   ├── ingest.py         # File loading + chunking
│   ├── embeddings.py     # Gemini / local embedding providers
│   ├── vector_store.py   # Persistent cosine-similarity index
│   ├── llm.py            # Prompt template, Gemini / extractive answerers
│   └── config.py         # Settings from environment
├── ui/streamlit_app.py   # Chat interface
├── eval/                 # Evaluation script + labelled Q&A set
├── tests/                # Pytest suite
├── data/sample_docs/     # Demo documents
├── Dockerfile, docker-compose.yml
└── .github/workflows/ci.yml
```

---

## 🛣️ Roadmap
- [ ] Hybrid search (BM25 + vectors) and cross-encoder re-ranking
- [ ] FAISS / pgvector backend for large corpora
- [ ] Streaming responses
- [ ] User authentication and per-user document spaces
- [ ] Cloud deployment (Render / Google Cloud Run)

## 👩‍💻 Author
**Niharika Rao** — MCA (AI & ML), SGT University
[LinkedIn](https://linkedin.com/in/niharikarao22) · niharikar941@gmail.com

## 📄 License
MIT
