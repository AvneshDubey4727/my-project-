# GenAI: AI-Powered PDF Question Answering System

> **RAG-based Q&A system** — Upload any PDF and ask questions in natural language. Powered by **Google Gemini + FAISS + SentenceTransformers**.

---

## 🚀 Project Overview

This project implements a **Retrieval-Augmented Generation (RAG)** pipeline that allows users to:
- Upload any PDF document
- Ask natural language questions about the PDF
- Get accurate, grounded AI answers using **Google Gemini**

The system retrieves relevant chunks from the document using **FAISS vector search** and feeds them as context to Gemini, dramatically reducing AI hallucinations.

---

## 🏗️ Architecture

```
User Question
     │
     ▼
[SentenceTransformer Embeddings]
     │
     ▼
[FAISS Similarity Search] ──▶ Top-K Relevant Chunks
     │
     ▼
[Google Gemini LLM] ──▶ Grounded Answer
```

---

## 📁 Project Structure

```
GenAI_PDF_QA_System/
│
├── app.py               ← Main Streamlit web application
├── pdf_processor.py     ← PDF loading & text chunking
├── vector_store.py      ← FAISS embedding & search
├── qa_engine.py         ← Google Gemini LLM integration
├── config.py            ← Central configuration
├── dataset.csv          ← FAQ/QA dataset (35 Q&A pairs)
├── requirements.txt     ← Python dependencies
├── .streamlit/
│   └── secrets.toml     ← API key (DO NOT commit to GitHub)
└── README.md            ← This file
```

---

## ⚙️ Tech Stack

| Component | Technology |
|-----------|------------|
| **Web UI** | Streamlit |
| **LLM** | Google Gemini 1.5 Flash |
| **Embeddings** | SentenceTransformers (all-MiniLM-L6-v2) |
| **Vector Store** | FAISS (Facebook AI Similarity Search) |
| **PDF Loading** | LangChain + PyPDF |
| **Text Splitting** | LangChain RecursiveCharacterTextSplitter |
| **Language** | Python 3.10+ |

---

## 🛠️ Setup & Installation

### Step 1 — Clone or Download the Project
```bash
git clone https://github.com/your-username/GenAI_PDF_QA_System.git
cd GenAI_PDF_QA_System
```

### Step 2 — Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 3 — Get Your Free Gemini API Key
1. Go to [https://aistudio.google.com](https://aistudio.google.com)
2. Sign in with your Google account
3. Click **"Get API Key"** → **"Create API Key"**
4. Copy the key

### Step 4 — Run the App
```bash
streamlit run app.py
```

### Step 5 — Use the App
1. Enter your Gemini API key in the sidebar
2. Upload any PDF file
3. Type a question in the input box
4. Click **"Get Answer"**

---

## 📊 Dataset

The project includes `dataset.csv` — a curated Q&A dataset with **35 entries** covering:

| Category | Count |
|----------|-------|
| Fundamentals (RAG, Embeddings) | 8 |
| Vector Databases (FAISS, ChromaDB) | 5 |
| Frameworks & Libraries | 6 |
| Advanced RAG (HyDE, Hybrid Search) | 4 |
| Evaluation (RAGAS) | 4 |
| Deployment & API | 4 |
| Other Concepts | 4 |

---

## ☁️ Deployment on Streamlit Cloud

```bash
# 1. Push to GitHub
git add app.py requirements.txt pdf_processor.py vector_store.py qa_engine.py config.py dataset.csv
git commit -m "GenAI PDF QA System"
git push origin main

# 2. Go to https://streamlit.io/cloud
# 3. Connect your GitHub repo
# 4. Set main file: app.py
# 5. Add secret: GEMINI_KEY = your-api-key
# 6. Click Deploy!
```

---

## 📝 How RAG Works (Step by Step)

1. **PDF Upload** → PyPDF extracts text from each page
2. **Text Chunking** → RecursiveCharacterTextSplitter splits text into 500-char chunks with 50-char overlap
3. **Embedding** → all-MiniLM-L6-v2 converts each chunk to a 384-dim vector
4. **Indexing** → FAISS stores all vectors in a flat L2 index
5. **Query** → User question is embedded using the same model
6. **Retrieval** → FAISS finds top-K closest chunks
7. **Generation** → Gemini receives context + question and generates a grounded answer

---

## 🤝 Credits

- Dataset: [RAGs Workshop SISTEC — Kaggle](https://www.kaggle.com/code/nirmalgaud/rags-workshop-sistec)
- Embedding Model: [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- LLM: [Google Gemini 1.5 Flash](https://ai.google.dev/)
