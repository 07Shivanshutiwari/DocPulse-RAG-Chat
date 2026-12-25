# ⚡ DocPulse RAG: Grounded Document Intelligence
**🔗 [Live Demo](https://docpulse-app.streamlit.app/)**
DocPulse is a Retrieval-Augmented Generation (RAG) web app that answers questions from your PDFs and shows the source file and page. Built with Python, Streamlit, Google Gemini and ChromaDB.

## ✨ Key Features

- **Persistent vector storage:** Embeddings are stored locally in ChromaDB (`./chroma_db`), so indexed documents remain available after a restart.
- **Deduplication:** Chunk IDs are built from an MD5 file hash, page and chunk number, so re-indexing the same file does not create duplicate entries.
- **Category filtering:** Tag uploads as Technical Docs, Policies & Circulars, Academic & Research or General, and search within one category.
- **Grounding guardrail:** Chunks below an adjustable cosine similarity threshold (default 0.45) are discarded, and the model is told to report when nothing relevant is found. This reduces hallucinations but does not eliminate them.
- **Page citations:** Answers come with source cards showing file name, page, similarity score and a text snippet.
- **Streaming and multi-turn chat:** Uses the Gemini Interactions API, with token usage shown for each reply.

## 🛠️ Tech Stack

| Layer | Tool |
|---|---|
| UI | Streamlit |
| LLM | `gemini-3.5-flash-lite` |
| Embeddings | `gemini-embedding-001` |
| SDK | `google-genai` |
| Vector database | ChromaDB (cosine distance) |
| PDF parsing | pypdf |
| Configuration | python-dotenv |

## 🔍 How It Works

```mermaid
flowchart LR
    A[PDF upload] --> B[Chunk by page] --> C[Embed] --> D[(ChromaDB)]
    E[Question] --> F[Embed] --> D
    D --> G[Top 3 chunks above threshold] --> H[Gemini] --> I[Answer with sources]
```

1. **Ingestion:** Each page is split into 800-character chunks with a 150-character overlap, tagged with source, page and category.
2. **Indexing:** Each chunk is embedded and upserted into ChromaDB.
3. **Retrieval:** The question is embedded and matched against the selected category.
4. **Generation:** Matching chunks are added to a grounding prompt and the answer is streamed back.

## 📂 Project Structure

```text
├── app.py             # Application code
├── requirements.txt   # Dependencies
└── README.md
```

## 🚀 Run Locally

1. Clone the repository:

   ```bash
   git clone https://github.com/07Shivanshutiwari/DocPulse-RAG.git
   cd DocPulse-RAG
   ```

2. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # macOS / Linux
   source .venv/bin/activate
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Create a `.env` file in the project root:

   ```env
   GEMINI_API_KEY=your_api_key_here
   ```

5. Start the app:

   ```bash
   streamlit run app.py
   ```

## 🤝 Contributing

Contributions are welcome! Please fork the repository, create a feature branch (git checkout -b feature/amazing-feature), commit your changes, and open a Pull Request.

## 📄 License

Distributed under the MIT License. See LICENSE for more information.
