# ⚡ DocPulse-RAG — Grounded Document Intelligence

DocPulse-RAG is a full-stack Retrieval-Augmented Generation (RAG) web application built with Python, Streamlit, Google Gemini (google-genai), and ChromaDB. It transforms static PDF collections into a persistent, searchable knowledge base that delivers grounded answers with verifiable page-level citations.

## ✨ Key Features

• **Persistent Vector Storage (ChromaDB):** Indexes document embeddings locally in ./chroma_db using HNSW cosine search so your knowledge base persists across sessions without re-embedding overhead.
• **Smart Deduplication:** Generates deterministic chunk IDs via MD5 file hashing (<file_hash>_p<page>_c<chunk>) with upsert() to prevent duplicate entries when re-indexing files.
• **Metadata Category Filtering:** Tag and scope retrieval across custom domains (Technical Docs, Policies & Circulars, Academic & Research, General) using ChromaDB where filters.
• **Hallucination Guardrails:** Enforces a configurable Cosine Similarity threshold (default >= 0.45) and low-temperature generation (0.2) to block unsupported answers when relevant context is missing.
• **Verifiable Page Citations:** Extracts exact source filenames and page numbers during ingestion, rendering inline citations alongside expandable source cards with similarity scores and text snippets.
• **Real-Time Streaming & Multi-Turn Memory:** Uses the Google Gemini Interactions API (gemini-3.5-flash-lite + gemini-embedding-001) with previous_interaction_id state tracking and live token usage metrics.

## 🛠️ Tech Stack

• **Frontend / UI: Streamlit**
• **LLM & Embeddings: Google GenAI SDK (google-genai — gemini-3.5-flash-lite, gemini-embedding-001)**
• Vector Database: ChromaDB (PersistentClient with Cosine distance)
• PDF Parsing: PyPDF (PdfReader)
• Environment Management: Python dotenv

📂 Project Structure

Show Code
Download diagram SVG

## 🚀 Run Locally

1. Clone the repository:bash
git clone https://github.com/07Shivanshutiwari/DocPulse-RAG.git
cd DocPulse-RAG
Use code with caution.
2. Create and activate a virtual environment:bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate
Use code with caution.
3. Install dependencies:bash
pip install -r requirements.txt
Use code with caution.
4. Configure your API key:
Create a .env file in the project root and add your Google AI Studio key:env
GEMINI_API_KEY=your_actual_api_key_here
Use code with caution.
5. Launch the app:bash
streamlit run app.py
Use code with caution.

🔍 How It Works

1. Ingestion & Chunking: Uploaded PDFs are parsed page-by-page and split into overlapping chunks (800 characters with 150-character overlap) tagged with source, page, and category metadata.
2. Vector Indexing: Each chunk is embedded via gemini-embedding-001 and upserted into ChromaDB with an MD5-derived unique ID.
3. Filtered Retrieval: User queries are embedded and matched against ChromaDB using Cosine Similarity (1 - cosine_distance), filtered by the selected category and minimum confidence threshold.
4. Grounded Generation: Retrieved chunks are injected into a strict grounding prompt and streamed back via gemini-3.5-flash-lite with expandable source verification cards.