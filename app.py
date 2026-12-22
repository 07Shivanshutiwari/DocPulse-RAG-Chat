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
import numpy as np
import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader
from google import genai

# 1. Load API key & setup page
load_dotenv()
st.set_page_config(page_title="NSUT College Assistant", page_icon="🎓")
st.title("🎓 NSUT Academic & Placement Assistant")

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# 2. Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "previous_id" not in st.session_state:
    st.session_state.previous_id = None
if "chunks" not in st.session_state:
    st.session_state.chunks = []
if "chunk_vectors" not in st.session_state:
    st.session_state.chunk_vectors = []

# 3. RAG Helper Functions
def extract_and_chunk(uploaded_files, chunk_size=800, overlap=150):
    full_text = ""
    for file in uploaded_files:
        reader = PdfReader(file)
        for page_num, page in enumerate(reader.pages):
            text = page.extract_text()
            if text:
                full_text += f"\n[{file.name} - Page {page_num + 1}]\n" + text

    chunks = []
    start = 0
    while start < len(full_text):
        chunks.append(full_text[start : start + chunk_size])
        start += chunk_size - overlap
    return chunks

def get_embedding(text):
    res = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text,
    )
    return np.array(res.embeddings[0].values)

def retrieve_context(query, top_k=3):
    if not st.session_state.chunk_vectors:
        return ""
    q_vec = get_embedding(query)
    scores = [
        np.dot(q_vec, c_vec) / (np.linalg.norm(q_vec) * np.linalg.norm(c_vec))
        for c_vec in st.session_state.chunk_vectors
    ]
    top_indices = np.argsort(scores)[::-1][:top_k]
    return "\n\n---\n\n".join(st.session_state.chunks[i] for i in top_indices)

# 4. Sidebar: Upload & Index College PDFs
with st.sidebar:
    st.header("📄 College Knowledge Base")
    uploaded_files = st.file_uploader(
        "Upload NSUT PDFs (Notices, Syllabus, Placement Brochures)",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if uploaded_files and st.button("Process & Index PDFs", type="primary"):
        with st.spinner("Reading & embedding PDFs..."):
            chunks = extract_and_chunk(uploaded_files)
            vectors = [get_embedding(c) for c in chunks]
            st.session_state.chunks = chunks
            st.session_state.chunk_vectors = vectors
            # Reset conversation memory so answers use the new documents cleanly
            st.session_state.previous_id = None
        st.success(f"Indexed {len(chunks)} chunks from {len(uploaded_files)} PDF(s)!")

    if st.session_state.chunks:
        st.info(f"Active Knowledge Base: {len(st.session_state.chunks)} chunks loaded.")

# 5. Render previous chat messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# 6. Stream helper with RAG Context Augmentation
def stream_response(user_text):
    context = retrieve_context(user_text, top_k=3)

    if context:
        final_prompt = (
            "Answer the student's question using ONLY the college document context below. "
            "If the answer is not in the context, clearly say you couldn't find it in the uploaded PDFs.\n\n"
            f"### College Document Context:\n{context}\n\n"
            f"### Student Question:\n{user_text}"
        )
    else:
        final_prompt = user_text

    stream = client.interactions.create(
        model="gemini-3.5-flash-lite",
        input=final_prompt,
        previous_interaction_id=st.session_state.previous_id,
        system_instruction=(
            "You are an official NSUT Academic and Placement Assistant. "
            "Give clear, accurate, structured answers based on uploaded college documents."
        ),
        generation_config={
            "temperature": 0.3,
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

# 7. Handle new user input
if user_input := st.chat_input("Ask about NSUT NPTEL rules, courses, or placements..."):
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        try:
            full_reply = st.write_stream(stream_response(user_input))
            st.session_state.messages.append({"role": "assistant", "content": full_reply})

            usage = st.session_state.get("last_usage")
            if usage:
                st.caption(
                    f"Tokens — Input: {getattr(usage, 'total_input_tokens', 'N/A')} | "
                    f"Output: {getattr(usage, 'total_output_tokens', 'N/A')} | "
                    f"Total: {getattr(usage, 'total_tokens', 'N/A')}"
                )
        except Exception as e:
            st.error(f"Error: {e}")
