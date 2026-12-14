"""Streamlit chat UI for DocuMind. Talks to the FastAPI backend over HTTP.

Run:  streamlit run ui/streamlit_app.py
"""
import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="DocuMind – Chat with your documents", page_icon="📄", layout="wide")


def api(method: str, path: str, **kwargs):
    try:
        r = requests.request(method, f"{API_URL}{path}", timeout=150, **kwargs)
    except requests.ConnectionError:
        st.error(f"Cannot reach the API at {API_URL}. Is the backend running?")
        st.stop()
    if not r.ok:
        is_json = r.headers.get("content-type", "").startswith("application/json")
        detail = r.json().get("detail", r.text) if is_json else r.text
        st.session_state.last_error = f"Error {r.status_code}: {detail}"
        st.error(st.session_state.last_error)
        return None
    return r.json()


# ---------------- Sidebar: documents ----------------
with st.sidebar:
    st.header("📚 Knowledge base")
    health = api("get", "/health")
    if health:
        st.caption(f"LLM: `{health['llm']}` · Embeddings: `{health['embedder']}`")

    uploads = st.file_uploader("Upload PDF / TXT / MD", type=["pdf", "txt", "md"], accept_multiple_files=True)
    if uploads and st.button("Index documents", type="primary"):
        for f in uploads:
            with st.spinner(f"Indexing {f.name}..."):
                res = api("post", "/documents", files={"file": (f.name, f.getvalue())})
            if res:
                st.success(f"{res['filename']}: {res['chunks']} chunks")

    docs = api("get", "/documents") or []
    st.subheader("Indexed documents")
    if not docs:
        st.info("No documents yet.")
    for d in docs:
        c1, c2 = st.columns([4, 1])
        c1.write(f"**{d['filename']}** · {d['chunks']} chunks")
        if c2.button("🗑", key=f"del-{d['filename']}"):
            api("delete", f"/documents/{d['filename']}")
            st.rerun()

    scope = st.selectbox("Search in", ["All documents"] + [d["filename"] for d in docs])
    top_k = st.slider(
        "Chunks to retrieve (top-k)", 1, 10, 6,
        help="How many pieces of your document are sent to the AI for each question.",
    )
    if st.button("Clear chat"):
        st.session_state.messages = []

# ---------------- Main: chat ----------------
st.title("📄 DocuMind")
st.caption("Ask questions about your documents. Every answer is grounded in your files, with citations.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        for s in msg.get("sources", []):
            page = f" · page {s['page']}" if s["page"] else ""
            with st.expander(f"[{s['id']}] {s['source']}{page} · relevance {s['score']:.2f}"):
                st.write(s["snippet"] + "…")

if question := st.chat_input("Ask something about your documents..."):
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages[-6:]]
    st.session_state.messages.append({"role": "user", "content": question})
    payload = {"question": question, "top_k": top_k, "history": history,
               "source": None if scope == "All documents" else scope}
    with st.spinner("Thinking..."):
        res = api("post", "/ask", json=payload)
    if res:
        st.session_state.messages.append(
            {"role": "assistant", "content": res["answer"] + f"\n\n_⏱ {res['latency_ms']} ms · {res['model']}_",
             "sources": res["sources"]}
        )
    else:
        # Keep the error visible in the chat instead of losing it on rerun
        err = st.session_state.get("last_error", "Unknown error")
        st.session_state.messages.append({"role": "assistant", "content": f"⚠️ **Could not get an answer.**\n\n{err}"})
    st.rerun()
