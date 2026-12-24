DocPulse-RAG

Intelligent Document Processing & Retrieval-Augmented Generation (RAG) Engine
Transform static documents into an interactive, context-aware knowledge base with high-precision semantic search and grounded LLM responses.

📖 Overview

DocPulse-RAG is a modular Retrieval-Augmented Generation pipeline built to ingest, chunk, embed, and query complex document repositories. By combining dense vector retrieval with context-aware prompt engineering, DocPulse-RAG minimizes hallucinations and provides verifiable, source-cited answers.

✨ Key Features

• Multi-Format Ingestion: Seamlessly parse .pdf, .docx, .txt, and .md files.
• Intelligent Chunking: Configurable recursive character and semantic text splitting with overlap preservation.
• Vector Store Integration: Fast similarity search powered by pluggable vector databases (e.g., FAISS, ChromaDB, Qdrant).
• Grounded Generation: Strict context-adherence prompting with inline source citations and page references.
• Modular Architecture: Easily swap embedding models, vector stores, and LLM providers.

🏗️ System Architecture

Show Code
Download diagram SVG

📁 Project Structure

Show Code
Download diagram SVG

🚀 Getting Started


1. Prerequisites

• Python 3.10+
• API Key for your chosen LLM/Embedding provider (e.g., OpenAI, HuggingFace, Gemini)

2. Installation

Clone the repository and install the required dependencies:
bash
git clone https://github.com/your-username/DocPulse-RAG.git
cd DocPulse-RAG
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
Use code with caution.

3. Configuration

Copy the example environment file and add your credentials:
bash
cp .env.example .env
Use code with caution.
Update .env with your keys:
env
LLM_API_KEY=your_api_key_here
EMBEDDING_MODEL=text-embedding-3-small
VECTOR_DB_PATH=./vector_store
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
Use code with caution.

💻 Usage


Ingest Documents

Place your target documents inside the data/ directory and run the ingestion pipeline:
bash
python src/ingestion/ingest.py --source ./data
Use code with caution.

Query the Knowledge Base

Run the interactive CLI or start the API server to begin asking questions:
bash
python src/app.py --query "Summarize the key compliance requirements in Q3."
Use code with caution.

🛠️ Tech Stack

• Orchestration: LangChain / LlamaIndex (update as applicable)
• Embeddings: OpenAI / HuggingFace Sentence-Transformers
• Vector Database: FAISS / ChromaDB
• Backend / UI: FastAPI / Streamlit

🗺️ Roadmap

• [x] Core document ingestion and chunking pipeline
• [x] Vector similarity retrieval with metadata filtering
• [ ] Hybrid search (BM25 + Dense Vector) with Cross-Encoder reranking
• [ ] Web UI for interactive document uploads and chat history
• [ ] Dockerized deployment setup

🤝 Contributing

Contributions are welcome! Please fork the repository, create a feature branch (git checkout -b feature/amazing-feature), commit your changes, and open a Pull Request.

📄 License

Distributed under the MIT License. See LICENSE for more information.