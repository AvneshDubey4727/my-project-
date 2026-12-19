# ============================================================
# GenAI: AI-Powered PDF Question Answering System
# Main Application File — Streamlit Web UI
# Author : RAG Workshop Project
# ============================================================

import streamlit as st
import os
import tempfile

from pdf_processor import load_and_chunk_pdf
from vector_store import build_faiss_index, search_index
from qa_engine import get_gemini_answer
from config import APP_TITLE, APP_DESCRIPTION, CHUNK_SIZE, CHUNK_OVERLAP, TOP_K

# ─────────────────────────────────────────────
# Page Configuration
# ─────────────────────────────────────────────
st.set_page_config(
    page_title=APP_TITLE,
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# Custom CSS Styling
# ─────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1a73e8;
        text-align: center;
        padding: 10px 0 5px 0;
    }
    .sub-header {
        font-size: 1rem;
        color: #555;
        text-align: center;
        margin-bottom: 20px;
    }
    .answer-box {
        background-color: #f0f7ff;
        border-left: 4px solid #1a73e8;
        padding: 15px 20px;
        border-radius: 8px;
        margin-top: 10px;
    }
    .context-box {
        background-color: #fff8e1;
        border-left: 4px solid #f9a825;
        padding: 12px 16px;
        border-radius: 6px;
        font-size: 0.85rem;
    }
    .metric-card {
        background: #e8f5e9;
        border-radius: 8px;
        padding: 10px;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────
st.markdown(f'<div class="main-header">📄 {APP_TITLE}</div>', unsafe_allow_html=True)
st.markdown(f'<div class="sub-header">{APP_DESCRIPTION}</div>', unsafe_allow_html=True)
st.divider()

# ─────────────────────────────────────────────
# Sidebar — Configuration
# ─────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Configuration")

    # API Key Input
    api_key = st.text_input(
        "🔑 Gemini API Key",
        type="password",
        placeholder="Paste your Gemini API key...",
        help="Get your free key at: https://aistudio.google.com",
    )
    if api_key:
        st.success("API Key set ✅")
    else:
        st.warning("Enter Gemini API key to enable AI answers")

    st.divider()

    # Chunking Settings
    st.subheader("📐 Chunking Settings")
    chunk_size = st.slider("Chunk Size", 100, 1000, CHUNK_SIZE, step=50)
    chunk_overlap = st.slider("Chunk Overlap", 0, 200, CHUNK_OVERLAP, step=10)
    top_k = st.slider("Top K Results", 1, 10, TOP_K)

    st.divider()

    # App Info
    st.info(
        "**How it works:**\n"
        "1. Upload a PDF\n"
        "2. PDF is split into chunks\n"
        "3. Chunks are embedded with SentenceTransformers\n"
        "4. Your question retrieves top-K relevant chunks\n"
        "5. Gemini generates an answer from context"
    )

# ─────────────────────────────────────────────
# Session State Initialization
# ─────────────────────────────────────────────
if "index" not in st.session_state:
    st.session_state.index = None
if "texts" not in st.session_state:
    st.session_state.texts = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "pdf_name" not in st.session_state:
    st.session_state.pdf_name = ""

# ─────────────────────────────────────────────
# Main Layout — Two Columns
# ─────────────────────────────────────────────
col1, col2 = st.columns([1, 1], gap="large")

# ── Left Column: PDF Upload ──
with col1:
    st.subheader("📂 Upload PDF Document")

    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"],
        help="Upload any PDF — research paper, textbook, manual, report, etc.",
    )

    if uploaded_file:
        if uploaded_file.name != st.session_state.pdf_name:
            with st.spinner("⏳ Processing PDF — loading, chunking, embedding..."):
                # Save to temp file
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded_file.read())
                    tmp_path = tmp.name

                # Load and chunk
                texts = load_and_chunk_pdf(tmp_path, chunk_size, chunk_overlap)

                # Build FAISS index
                index = build_faiss_index(texts)

                # Store in session state
                st.session_state.index = index
                st.session_state.texts = texts
                st.session_state.pdf_name = uploaded_file.name
                st.session_state.chat_history = []

                os.unlink(tmp_path)

            st.success(f"✅ PDF indexed successfully!")

        # PDF stats
        st.markdown("### 📊 Document Stats")
        m1, m2 = st.columns(2)
        m1.metric("📄 Total Chunks", len(st.session_state.texts))
        m2.metric("📝 PDF Name", st.session_state.pdf_name[:18] + "...")

        # Show sample chunks
        with st.expander("🔍 Preview indexed chunks"):
            for i, chunk in enumerate(st.session_state.texts[:3]):
                st.markdown(f"**Chunk {i+1}:**")
                st.markdown(f'<div class="context-box">{chunk[:300]}...</div>', unsafe_allow_html=True)
                st.write("")

    else:
        st.info("👆 Upload a PDF to get started")

# ── Right Column: Q&A Interface ──
with col2:
    st.subheader("💬 Ask Questions About Your PDF")

    if st.session_state.index is not None:
        question = st.text_input(
            "❓ Your Question",
            placeholder="e.g. What is the main topic of this document?",
        )

        ask_btn = st.button("🚀 Get Answer", type="primary", use_container_width=True)

        if ask_btn and question:
            if not api_key:
                st.error("❌ Please enter your Gemini API Key in the sidebar.")
            else:
                with st.spinner("🔎 Searching document and generating answer..."):
                    # Retrieve relevant chunks
                    context_chunks = search_index(
                        st.session_state.index,
                        st.session_state.texts,
                        question,
                        top_k,
                    )
                    context = "\n\n".join(context_chunks)

                    # Get Gemini answer
                    answer = get_gemini_answer(api_key, question, context)

                # Display answer
                st.markdown("### 🤖 Answer")
                st.markdown(f'<div class="answer-box">{answer}</div>', unsafe_allow_html=True)

                # Show retrieved context
                with st.expander("📖 Context used to answer"):
                    for i, chunk in enumerate(context_chunks):
                        st.markdown(f"**Retrieved Chunk {i+1}:**")
                        st.markdown(f'<div class="context-box">{chunk}</div>', unsafe_allow_html=True)
                        st.write("")

                # Save to chat history
                st.session_state.chat_history.append({"q": question, "a": answer})

        # ── Chat History ──
        if st.session_state.chat_history:
            st.divider()
            st.subheader("🗂️ Chat History")
            for i, entry in enumerate(reversed(st.session_state.chat_history)):
                with st.expander(f"Q{len(st.session_state.chat_history)-i}: {entry['q'][:60]}..."):
                    st.markdown(f"**Q:** {entry['q']}")
                    st.markdown(f'<div class="answer-box">{entry["a"]}</div>', unsafe_allow_html=True)

            if st.button("🗑️ Clear History"):
                st.session_state.chat_history = []
                st.rerun()

    else:
        st.info("👈 Please upload a PDF first to start asking questions.")

# ─────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────
st.divider()
st.markdown(
    "<center style='color:#999; font-size:0.8rem;'>GenAI PDF Q&A System | Powered by Google Gemini + FAISS + SentenceTransformers | RAG Workshop Project</center>",
    unsafe_allow_html=True,
)
