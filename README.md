# 🎓 NSUT Academic & Placement RAG Assistant

An end-to-end Retrieval-Augmented Generation (RAG) web application built with **Python**, **Streamlit**, **Google Gemini (`google-genai`)**, and **ChromaDB**.

## ✨ Key Features
- **Persistent Vector Storage:** Uses ChromaDB with MD5 file hashing to persist and deduplicate document embeddings across sessions.
- **Metadata Filtering:** Tag and filter college documents by category (`Placements`, `Academics`, `Notices & Circulars`, `General`).
- **Hallucination Guardrails:** Enforces a configurable Cosine Similarity threshold (`>= 0.45`) to block low-confidence answers.
- **Verifiable Page Citations:** Displays exact source filenames, page numbers, similarity scores, and text snippets for every response.
- **Real-Time Streaming & Multi-Turn Memory:** Powered by the Gemini Interactions API (`gemini-3.5-flash-lite` & `gemini-embedding-001`).# 🎓 NSUT Academic & Placement RAG Assistant

An end-to-end Retrieval-Augmented Generation (RAG) web application built with **Python**, **Streamlit**, **Google Gemini (`google-genai`)**, and **ChromaDB**.

## ✨ Key Features
- **Persistent Vector Storage:** Uses ChromaDB with MD5 file hashing to persist and deduplicate document embeddings across sessions.
- **Metadata Filtering:** Tag and filter college documents by category (`Placements`, `Academics`, `Notices & Circulars`, `General`).
- **Hallucination Guardrails:** Enforces a configurable Cosine Similarity threshold (`>= 0.45`) to block low-confidence answers.
- **Verifiable Page Citations:** Displays exact source filenames, page numbers, similarity scores, and text snippets for every response.
- **Real-Time Streaming & Multi-Turn Memory:** Powered by the Gemini Interactions API (`gemini-3.5-flash-lite` & `gemini-embedding-001`).

## 🚀 Run Locally
1. Clone the repo and create a virtual environment:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. Create a `.env` file in the root folder and add your key:
   ```env
   GEMINI_API_KEY=your_api_key_here
   ```
3. Launch the Streamlit app:
   ```bash
   streamlit run app.py
   ```# 🎓 NSUT Academic & Placement RAG Assistant

An end-to-end Retrieval-Augmented Generation (RAG) web application built with **Python**, **Streamlit**, **Google Gemini (`google-genai`)**, and **ChromaDB**.

## ✨ Key Features
- **Persistent Vector Storage:** Uses ChromaDB with MD5 file hashing to persist and deduplicate document embeddings across sessions.
- **Metadata Filtering:** Tag and filter college documents by category (`Placements`, `Academics`, `Notices & Circulars`, `General`).
- **Hallucination Guardrails:** Enforces a configurable Cosine Similarity threshold (`>= 0.45`) to block low-confidence answers.
- **Verifiable Page Citations:** Displays exact source filenames, page numbers, similarity scores, and text snippets for every response.
- **Real-Time Streaming & Multi-Turn Memory:** Powered by the Gemini Interactions API (`gemini-3.5-flash-lite` & `gemini-embedding-001`).

## 🚀 Run Locally
1. Clone the repo and create a virtual environment:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. Create a `.env` file in the root folder and add your key:
   ```env
   GEMINI_API_KEY=your_api_key_here
   ```
3. Launch the Streamlit app:
   ```bash
   streamlit run app.py
   ```

## 🚀 Run Locally
1. Clone the repo and create a virtual environment:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. Create a `.env` file in the root folder and add your key:
   ```env
   GEMINI_API_KEY=your_api_key_here
   ```
3. Launch the Streamlit app:
   ```bash
   streamlit run app.py
   ```
