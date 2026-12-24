# import os
# import streamlit as st
# from dotenv import load_dotenv
# from google import genai

# # 1. Load API key & setup page
# load_dotenv()
# st.set_page_config(page_title="College Assistant", page_icon="🎓")
# st.title("🎓 College Academic & Placement Assistant")

# client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# # 2. Initialize session state for UI history & Interactions API memory
# if "messages" not in st.session_state:
#     st.session_state.messages = []
# if "previous_id" not in st.session_state:
#     st.session_state.previous_id = None

# # 3. Render previous chat messages
# for msg in st.session_state.messages:
#     with st.chat_message(msg["role"]):
#         st.markdown(msg["content"])

# # 4. Stream helper for Streamlit's st.write_stream
# def stream_response(user_text):
#     stream = client.interactions.create(
#         model="gemini-3.5-flash-lite",
#         input=user_text,
#         previous_interaction_id=st.session_state.previous_id,
#         system_instruction=(
#             "You are a helpful College Academic and Placement Assistant. "
#             "Keep answers concise, structured, and practical."
#         ),
#         generation_config={
#             "temperature": 0.5,
#             "max_output_tokens": 800,
#         },
#         stream=True,
#     )
#     for event in stream:
#         if hasattr(event, "delta") and getattr(event.delta, "text", None):
#             yield event.delta.text
#         if hasattr(event, "interaction") and event.interaction:
#             st.session_state.previous_id = event.interaction.id
#             st.session_state.last_usage = getattr(event.interaction, "usage", None)

# # 5. Handle user input
# if user_input := st.chat_input("Ask about placements, coding prep, or academics..."):
#     st.session_state.messages.append({"role": "user", "content": user_input})
#     with st.chat_message("user"):
#         st.markdown(user_input)

#     with st.chat_message("assistant"):
#         try:
#             full_reply = st.write_stream(stream_response(user_input))
#             st.session_state.messages.append({"role": "assistant", "content": full_reply})

#             # Show token count subtly below the reply
#             usage = st.session_state.get("last_usage")
#             if usage:
#                 st.caption(
#                     f"Tokens — Input: {getattr(usage, 'total_input_tokens', 'N/A')} | "
#                     f"Output: {getattr(usage, 'total_output_tokens', 'N/A')} | "
#                     f"Total: {getattr(usage, 'total_tokens', 'N/A')}"
#                 )
#         except Exception as e:
#             st.error(f"Error: {e}")
import os
import hashlib
import chromadb
import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader
from google import genai

# 1. Load API key & setup page
load_dotenv()
st.set_page_config(page_title="NSUT RAG Assistant", page_icon="🎓", layout="wide")
st.title("🎓 NSUT Academic & Placement RAG Assistant")

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# 2. Initialize Persistent ChromaDB Client & Collection
@st.cache_resource
def get_chroma_collection():
    chroma_client = chromadb.PersistentClient(path="./chroma_db")
    return chroma_client.get_or_create_collection(
        name="nsut_knowledge_base",
        metadata={"hnsw:space": "cosine"},  # Use Cosine distance
    )

collection = get_chroma_collection()

# 3. Initialize Session State
if "messages" not in st.session_state:
    st.session_state.messages = []
if "previous_id" not in st.session_state:
    st.session_state.previous_id = None

# 4. Helper Functions (Chunking with Metadata, Embedding, Filtered Retrieval)
def get_embedding(text):
    res = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text,
    )
    return res.embeddings[0].values

def index_pdfs(uploaded_files, category, chunk_size=800, overlap=150):
    total_chunks = 0
    for file in uploaded_files:
        file_bytes = file.getvalue()
        file_hash = hashlib.md5(file_bytes).hexdigest()[:8]
        reader = PdfReader(file)

        for page_num, page in enumerate(reader.pages, start=1):
            text = page.extract_text()
            if not text or not text.strip():
                continue

            start = 0
            chunk_idx = 0
            while start < len(text):
                chunk_text = text[start : start + chunk_size].strip()
                if chunk_text:
                    chunk_id = f"{file_hash}_p{page_num}_c{chunk_idx}"
                    embedding = get_embedding(chunk_text)

                    # Upsert into ChromaDB with rich metadata
                    collection.upsert(
                        ids=[chunk_id],
                        embeddings=[embedding],
                        documents=[chunk_text],
                        metadatas=[
                            {
                                "source": file.name,
                                "page": page_num,
                                "category": category,
                            }
                        ],
                    )
                    total_chunks += 1
                    chunk_idx += 1

                start += chunk_size - overlap
    return total_chunks

def retrieve_context(query, category_filter="All", top_k=3, min_similarity=0.45):
    if collection.count() == 0:
        return "", []

    q_vec = get_embedding(query)

    # Apply metadata filter if a specific category is chosen
    where_clause = None if category_filter == "All" else {"category": category_filter}

    results = collection.query(
        query_embeddings=[q_vec],
        n_results=min(top_k, collection.count()),
        where=where_clause,
        include=["documents", "metadatas", "distances"],
    )

    if not results["documents"] or not results["documents"][0]:
        return "", []

    valid_chunks = []
    citations = []

    for doc, meta, dist in zip(
        results["documents"][0], results["metadatas"][0], results["distances"][0]
    ):
        # Chroma cosine distance = 1 - cosine_similarity
        similarity = 1 - dist
        if similarity >= min_similarity:
            valid_chunks.append(
                f"[Source: {meta['source']} | Page {meta['page']} | Category: {meta['category']}]\n{doc}"
            )
            citations.append(
                {
                    "source": meta["source"],
                    "page": meta["page"],
                    "category": meta["category"],
                    "score": round(similarity, 3),
                    "snippet": doc[:220] + "...",
                }
            )

    return "\n\n---\n\n".join(valid_chunks), citations

# 5. Sidebar: Document Ingestion, Metadata Tagging & Search Filters
with st.sidebar:
    st.header("📂 Knowledge Base Manager")
    st.metric("Total Indexed Chunks (Persistent)", collection.count())

    upload_category = st.selectbox(
        "Tag Uploaded PDFs as Category:",
        ["Placements", "Academics", "Notices & Circulars", "General"],
    )

    uploaded_files = st.file_uploader(
        "Upload College PDFs",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if uploaded_files and st.button("Index into ChromaDB", type="primary"):
        with st.spinner("Chunking, embedding & persisting to ChromaDB..."):
            added = index_pdfs(uploaded_files, upload_category)
            st.session_state.previous_id = None
        st.success(f"Saved {added} chunks under '{upload_category}'!")
        st.rerun()

    st.divider()
    st.header("🔍 Search & Filter Settings")
    search_category = st.selectbox(
        "Filter Answers by Category:",
        ["All", "Placements", "Academics", "Notices & Circulars", "General"],
    )
    min_score = st.slider(
        "Minimum Similarity Threshold",
        min_value=0.0,
        max_value=0.9,
        value=0.45,
        step=0.05,
        help="Blocks low-confidence matches to prevent hallucinations.",
    )

    st.divider()
    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        st.session_state.previous_id = None
        st.rerun()

# 6. Render Previous Chat Messages & Citations
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("citations"):
            with st.expander("📚 Verified Sources & Page Citations"):
                for c in msg["citations"]:
                    st.markdown(
                        f"- **{c['source']}** (Page **{c['page']}** | `{c['category']}` | Similarity: `{c['score']}`)\n"
                        f"  > *{c['snippet']}*"
                    )

# 7. Stream Response with Grounded Context & Citations
def stream_response(user_text, context):
    if context:
        final_prompt = (
            "You are an accurate NSUT Academic & Placement Assistant. "
            "Answer the student's question using ONLY the verified document excerpts below. "
            "Cite the document name and page number inline (e.g., [Notice.pdf, Page 2]). "
            "If the excerpts do not contain the answer, clearly state that the uploaded documents do not cover this.\n\n"
            f"### Verified Context:\n{context}\n\n"
            f"### Student Question:\n{user_text}"
        )
    else:
        final_prompt = (
            "No matching documents passed the similarity threshold in the knowledge base for this query. "
            "Politely inform the student that you couldn't find verified information in the uploaded PDFs "
            f"under category '{search_category}', and suggest uploading the relevant PDF or lowering the threshold.\n\n"
            f"Student Question: {user_text}"
        )

    stream = client.interactions.create(
        model="gemini-3.5-flash-lite",
        input=final_prompt,
        previous_interaction_id=st.session_state.previous_id,
        generation_config={
            "temperature": 0.2,  # Low temperature for strict factual grounding
            "max_output_tokens": 900,
        },
        stream=True,
    )
    for event in stream:
        if hasattr(event, "delta") and getattr(event.delta, "text", None):
            yield event.delta.text
        if hasattr(event, "interaction") and event.interaction:
            st.session_state.previous_id = event.interaction.id
            st.session_state.last_usage = getattr(event.interaction, "usage", None)

# 8. Handle New User Input
if user_input := st.chat_input("Ask a question grounded in your indexed PDFs..."):
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        try:
            context, citations = retrieve_context(
                user_input,
                category_filter=search_category,
                top_k=3,
                min_similarity=min_score,
            )
            full_reply = st.write_stream(stream_response(user_input, context))

            if citations:
                with st.expander("📚 Verified Sources & Page Citations"):
                    for c in citations:
                        st.markdown(
                            f"- **{c['source']}** (Page **{c['page']}** | `{c['category']}` | Similarity: `{c['score']}`)\n"
                            f"  > *{c['snippet']}*"
                        )

            usage = st.session_state.get("last_usage")
            if usage:
                st.caption(
                    f"Tokens — Input: {getattr(usage, 'total_input_tokens', 'N/A')} | "
                    f"Output: {getattr(usage, 'total_output_tokens', 'N/A')} | "
                    f"Total: {getattr(usage, 'total_tokens', 'N/A')}"
                )

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": full_reply,
                    "citations": citations,
                }
            )
        except Exception as e:
            st.error(f"Error: {e}")
