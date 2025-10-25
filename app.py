# app.py
import os
import tempfile
import time
import json
import shutil
from pathlib import Path

import numpy as np
import faiss
import streamlit as st
from sentence_transformers import SentenceTransformer
from openai import OpenAI
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4

from utils.pdf_utils import extract_texts_from_files
from utils.text_processing import chunk_text

# ---------------------------
# App config
# ---------------------------
st.set_page_config(page_title="RAG Research Assistant", page_icon="🧠", layout="wide")
ROOT = Path(__file__).resolve().parent
ASSETS_DIR = ROOT / "assets"
DATA_DIR = ROOT / "data"
INDEX_DIR = ROOT / "index_store"
INDEX_DIR.mkdir(exist_ok=True)

# Header
with st.container():
    cols = st.columns([0.12, 0.88])
    if (ASSETS_DIR / "logo.png").exists():
        cols[0].image(str(ASSETS_DIR / "logo.png"))
    cols[1].markdown("# 🧠 RAG Research Assistant")
    cols[1].write("Upload PDFs, build a searchable index, and ask research questions. Neat, fast and presentable.")


# Sidebar - settings & controls
st.sidebar.header("⚙ Settings")
api_key_env = os.getenv("OPENAI_API_KEY", "")
api_key = st.sidebar.text_input("OpenAI API Key", value=api_key_env, type="password")
if not api_key:
    st.sidebar.error("OpenAI key required. Set OPENAI_API_KEY env or type it here.")
    st.stop()

client = OpenAI(api_key=api_key)

model_name = st.sidebar.selectbox("LLM Model", ("gpt-4", "gpt-4o", "gpt-4o-mini"), index=0)
embed_model_name = st.sidebar.text_input("Embedding model (sentence-transformers)", value="all-MiniLM-L6-v2")
chunk_size = st.sidebar.number_input("Chunk size (chars)", min_value=300, max_value=2000, value=800, step=100)
overlap = st.sidebar.number_input("Chunk overlap (chars)", min_value=0, max_value=800, value=150, step=50)
top_k = st.sidebar.number_input("Top-k retrieval", min_value=1, max_value=10, value=3, step=1)
ocr_enabled = st.sidebar.checkbox("Enable OCR fallback (requires poppler & tesseract)", value=True)
persist_index = st.sidebar.checkbox("Persist index to disk", value=True)
clear_session = st.sidebar.button("🔄 Reset session (clear everything)")

if clear_session:
    for k in list(st.session_state.keys()):
        del st.session_state[k]
    shutil.rmtree(INDEX_DIR, ignore_errors=True)
    INDEX_DIR.mkdir(exist_ok=True)
    st.experimental_rerun()

st.sidebar.markdown("---")
st.sidebar.markdown("Developed by a coder — ready to impress. No prompts. No questions.")

# Upload area
st.header("1) Upload PDFs")
uploaded_files = st.file_uploader("Drag & drop PDFs here or click to browse", type=["pdf"], accept_multiple_files=True)

if not uploaded_files:
    st.info("Upload one or more PDFs to start (you can also use the sample files in /data).")
    # show sample files if present
    sample_dir = DATA_DIR
    if sample_dir.exists():
        sample_files = list(sample_dir.glob("*.pdf"))
        if sample_files:
            st.write("Sample PDFs available in `data/`.")
    st.stop()

# Extract text and build index action
if "index_ready" not in st.session_state:
    st.session_state["index_ready"] = False

if st.button("🔧 Extract text & build index"):
    # Extract
    with st.spinner("Extracting text from uploaded PDFs..."):
        docs = extract_texts_from_files(uploaded_files, ocr_if_empty=ocr_enabled, show_progress=False)
    st.session_state["documents"] = docs

    total_chars = sum(len(d["text"]) for d in docs)
    st.success(f"Extracted text from {len(docs)} files ({total_chars:,} characters).")

    # Chunking
    with st.spinner("Chunking text..."):
        all_chunks = []
        chunk_sources = []
        for d in docs:
            doc_chunks = chunk_text(d["text"], chunk_size=chunk_size, overlap=overlap)
            all_chunks.extend(doc_chunks)
            chunk_sources.extend([d["filename"]] * len(doc_chunks))
    if not all_chunks:
        st.error("No chunks created. The PDFs may be scanned images and OCR failed.")
        st.stop()
    st.session_state["all_chunks"] = all_chunks
    st.session_state["chunk_sources"] = chunk_sources
    st.success(f"Created {len(all_chunks)} chunks.")

    # Embeddings
    with st.spinner("Loading embedding model and computing embeddings (local CPU)..."):
        embed_model = SentenceTransformer(embed_model_name)
        embeddings = np.array([embed_model.encode(c) for c in all_chunks], dtype="float32")
    st.session_state["embed_model_name"] = embed_model_name
    st.session_state["embeddings_shape"] = embeddings.shape
    st.success("Embeddings computed.")

    # Build FAISS
    with st.spinner("Building FAISS index..."):
        dim = embeddings.shape[1]
        index = faiss.IndexFlatL2(dim)
        index.add(embeddings)
    st.session_state["index"] = index
    st.session_state["embed_model"] = embed_model
    st.session_state["index_ready"] = True
    st.success("FAISS index ready.")

    # Persist index and metadata
    if persist_index:
        idx_path = INDEX_DIR / "faiss_index.bin"
        emb_path = INDEX_DIR / "embeddings.npy"
        meta_path = INDEX_DIR / "meta.json"
        faiss.write_index(index, str(idx_path))
        np.save(str(emb_path), embeddings)
        meta = {
            "chunk_count": len(all_chunks),
            "chunk_size": chunk_size,
            "overlap": overlap,
            "embed_model": embed_model_name,
            "created_at": time.time(),
            "sources": list(set([d["filename"] for d in docs]))
        }
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        st.success(f"Index persisted to `{idx_path}` and `{emb_path}`.")

# If index was previously created and saved in session, use it
if not st.session_state.get("index_ready"):
    st.info("Build the index to enable querying.")
    st.stop()

# Query UI
st.header("2) Ask questions (RAG + LLM)")
if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []

query = st.text_input("Enter a research question or prompt and press Enter")

ask_button = st.button("Ask")
if ask_button or (query and st.session_state.get("_last_query") != query):
    if not query:
        st.warning("Please type a question.")
    else:
        st.session_state["_last_query"] = query
        embed_model = st.session_state["embed_model"]
        index = st.session_state["index"]
        all_chunks = st.session_state["all_chunks"]
        chunk_sources = st.session_state["chunk_sources"]

        # embed query and search
        q_vec = embed_model.encode([query]).astype("float32")
        D, I = index.search(np.array(q_vec), int(top_k))
        retrieved = []
        for ridx in I[0]:
            if 0 <= ridx < len(all_chunks):
                retrieved.append({"chunk": all_chunks[ridx], "source": chunk_sources[ridx], "index": int(ridx)})

        # build prompt
        context_parts = []
        for r in retrieved:
            header = f"Source: {r['source']} (chunk {r['index']})\n"
            context_parts.append(header + r["chunk"])
        context = "\n\n---\n\n".join(context_parts)

        prompt = f"""You are an expert research assistant. Use ONLY the context provided below to answer the user's question concisely.
Question:
{query}

Context:
{context}

Deliver:
1) A short structured answer (2-6 lines).
2) 3-6 bullet takeaway points with citations of the source filename where relevant.
If context doesn't contain the answer, say: "No answer found in provided documents."
"""

        with st.spinner("Calling LLM (generating summary)..."):
            resp = client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
            )

        # Grab response text (compatible with both response formats)
        try:
            result_text = resp.choices[0].message.content
        except Exception:
            # fallback older style
            result_text = getattr(resp.choices[0], "text", "")

        # Save to history
        st.session_state["chat_history"].append({
            "question": query,
            "answer": result_text,
            "retrieved": retrieved,
            "timestamp": time.time()
        })

# Chat history display
st.subheader("Conversation")
for entry in reversed(st.session_state["chat_history"]):
    st.markdown(f"**Q:** {entry['question']}")
    st.markdown(f"**A:** {entry['answer']}")
    if entry.get("retrieved"):
        cols = st.columns([0.8, 0.2])
        with cols[0]:
            st.markdown("**Sources used:**")
            for r in entry["retrieved"]:
                st.markdown(f"- `{r['source']}` (chunk {r['index']})")
        with cols[1]:
            if st.button("🔽 Save answer as PDF", key=f"pdf_{entry['timestamp']}"):
                # create and download PDF
                buffer = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
                doc = SimpleDocTemplate(buffer.name, pagesize=A4)
                styles = getSampleStyleSheet()
                story = [Paragraph("RAG Research Summary", styles["Title"]), Spacer(1, 12)]
                for para in entry["answer"].split("\n\n"):
                    story.append(Paragraph(para.replace("\n", "<br/>"), styles["Normal"]))
                    story.append(Spacer(1, 6))
                doc.build(story)
                with open(buffer.name, "rb") as f:
                    st.download_button("📥 Download PDF", f, file_name="research_summary.pdf", mime="application/pdf")
                try:
                    os.remove(buffer.name)
                except Exception:
                    pass
    st.markdown("---")

# Footer: download index and metadata
st.header("Downloads & Management")
cols = st.columns(3)
with cols[0]:
    if persist_index and (INDEX_DIR / "faiss_index.bin").exists():
        with open(INDEX_DIR / "faiss_index.bin", "rb") as f:
            st.download_button("📥 Download FAISS index (bin)", f, file_name="faiss_index.bin", mime="application/octet-stream")
with cols[1]:
    meta_path = INDEX_DIR / "meta.json"
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        st.json(meta)
with cols[2]:
    if st.button("🧹 Clear stored index files"):
        for p in INDEX_DIR.glob("*"):
            try:
                p.unlink()
            except Exception:
                pass
        st.success("Index files cleared.")

st.caption("Built for presentation: polished UI, OCR fallback, index persistence, and downloadable outputs.")
