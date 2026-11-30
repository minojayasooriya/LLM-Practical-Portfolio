import os
import fitz  # PyMuPDF
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

DOCS_DIR = "docs"
CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "university_docs"
EMBED_MODEL = "qwen3-embedding:0.6b"


def load_pdfs_from_directory(directory: str) -> list[Document]:
    os.makedirs(directory, exist_ok=True)
    docs: list[Document] = []
    for root, _, files in os.walk(directory):
        for filename in sorted(files):
            if filename.lower().endswith(".pdf"):
                pdf_path = os.path.join(root, filename)
                pdf = fitz.open(pdf_path)
                for page_num in range(len(pdf)):
                    text = pdf[page_num].get_text("text").strip()
                    if text:
                        docs.append(
                            Document(
                                page_content=text,
                                metadata={
                                    "source": filename,
                                    "page": page_num + 1,
                                },
                            )
                        )
                pdf.close()
    return docs


def ingest_documents(directory: str = DOCS_DIR) -> int:
    raw_docs = load_pdfs_from_directory(directory)
    if not raw_docs:
        print(f"No PDF text found in '{directory}/'. Add PDFs or upload them in the app.")
        return 0

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    chunks = splitter.split_documents(raw_docs)

    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR,
    )
    vectorstore.add_documents(chunks)
    print(f"Ingested {len(chunks)} chunks from {len(raw_docs)} PDF pages into '{CHROMA_DIR}/'.")
    return len(chunks)


if __name__ == "__main__":
    ingest_documents()
