from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "university_docs"
EMBED_MODEL = "qwen3-embedding:0.6b"
LLM_MODEL = "llama3.2:3b"


def get_retriever(k: int = 4):
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR,
    )
    return vectorstore.as_retriever(search_kwargs={"k": k})


def format_docs(docs) -> str:
    formatted = []
    for d in docs:
        src = d.metadata.get("source", "unknown")
        page = d.metadata.get("page", "?")
        formatted.append(f"[{src} - Page {page}]\n{d.page_content}")
    return "\n\n---\n\n".join(formatted)


def build_rag_chain(k: int = 4):
    retriever = get_retriever(k=k)
    llm = ChatOllama(model=LLM_MODEL, temperature=0.2)

    prompt = ChatPromptTemplate.from_template(
        """You are a helpful University AI Assistant. Answer the user's question using ONLY the provided university document context.
If the answer is not found in the context, state clearly that the provided documents do not contain that information.
Cite the source document name and page number when possible.

Context:
{context}

Question:
{question}

Answer:"""
    )

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain


def answer_question(question: str, k: int = 4) -> str:
    chain = build_rag_chain(k=k)
    return chain.invoke(question)


if __name__ == "__main__":
    print("University RAG CLI ready. Type 'exit' to quit.\n")
    rag_chain = build_rag_chain(k=4)
    while True:
        query = input("Ask a university question (or exit): ").strip()
        if not query:
            continue
        if query.lower() in {"exit", "quit"}:
            break
        response = rag_chain.invoke(query)
        print(f"\nAnswer: {response}\n")
