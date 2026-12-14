"""Offline evaluation of the RAG pipeline.

Metrics
-------
* Retrieval Hit@k   - is the correct document among the top-k retrieved chunks?
* MRR               - mean reciprocal rank of the first correct chunk
* Answer keyword recall - does the generated answer contain the expected facts?
* Avg latency (ms)

Usage:  python -m eval.evaluate --docs data/sample_docs --qa eval/sample_qa.json
"""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from app.config import Settings
from app.rag import RAGPipeline


def run(docs_dir: Path, qa_file: Path, top_k: int) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        import os

        os.environ["INDEX_DIR"] = tmp
        pipeline = RAGPipeline(Settings())
        for f in sorted(docs_dir.iterdir()):
            if f.suffix.lower() in {".pdf", ".txt", ".md"}:
                pipeline.ingest(f.name, f.read_bytes())

        qa = json.loads(qa_file.read_text(encoding="utf-8"))
        hits, rr, kw, latency = 0, 0.0, 0, 0
        for item in qa:
            res = pipeline.ask(item["question"], top_k=top_k)
            ranks = [s["id"] for s in res.sources if s["source"] == item["expected_source"]]
            if ranks:
                hits += 1
                rr += 1 / ranks[0]
            answer = res.answer.lower()
            if all(k.lower() in answer for k in item["expected_keywords"]):
                kw += 1
            latency += res.latency_ms

        n = len(qa)
        return {
            "questions": n,
            "llm": pipeline.llm.name,
            "embedder": pipeline.embedder.name,
            f"hit@{top_k}": round(hits / n, 3),
            "mrr": round(rr / n, 3),
            "answer_keyword_recall": round(kw / n, 3),
            "avg_latency_ms": round(latency / n, 1),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--docs", type=Path, default=Path("data/sample_docs"))
    parser.add_argument("--qa", type=Path, default=Path("eval/sample_qa.json"))
    parser.add_argument("--top-k", type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(run(args.docs, args.qa, args.top_k), indent=2))
