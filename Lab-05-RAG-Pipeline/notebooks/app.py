import os
import streamlit as st
from ingest import ingest_documents, DOCS_DIR
from rag_pipeline import answer_question

UPLOAD_DIR = "uploaded_pdfs"
os.makedirs(DOCS_DIR, exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)

st.set_page_config(page_title="University AI Assistant", page_icon="🎓", layout="centered")
st.title("🎓 University AI Assistant")
st.caption("Ask questions based on university documents")

with st.sidebar:
    st.header("📄 PDF Documents")
    uploaded_files = st.file_uploader(
        "Upload one or more PDFs",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if uploaded_files and st.button("Index Uploaded PDFs"):
        with st.spinner("Extracting text, creating embeddings, and indexing PDFs..."):
            for uf in uploaded_files:
                save_path = os.path.join(UPLOAD_DIR, uf.name)
                with open(save_path, "wb") as f:
                    f.write(uf.getbuffer())
            total_chunks = ingest_documents(UPLOAD_DIR)
        st.success(f"Indexed {total_chunks} chunks from {len(uploaded_files)} PDF(s)!")

    if st.button("Re-index 'docs/' Folder"):
        with st.spinner("Indexing PDFs in docs/ folder..."):
            total_chunks = ingest_documents(DOCS_DIR)
        st.success(f"Indexed {total_chunks} chunks from '{DOCS_DIR}/'!")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

prompt_input = st.chat_input("Ask your university question...")
if prompt_input:
    st.session_state.messages.append({"role": "user", "content": prompt_input})
    with st.chat_message("user"):
        st.markdown(prompt_input)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents and generating answer..."):
            reply = answer_question(prompt_input, k=4)
        st.markdown(reply)

    st.session_state.messages.append({"role": "assistant", "content": reply})
