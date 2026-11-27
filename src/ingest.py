import os
from pathlib import Path
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_postgres import PGVector

load_dotenv()

for k in ("OPENAI_API_KEY", "PGVECTOR_URL","PGVECTOR_COLLECTION"):
    if not os.getenv(k):
        raise RuntimeError(f"Environment variable {k} is not set")

openai_api_key = os.getenv("OPENAI_API_KEY")


def ingest_pdf():
    loader = PyPDFLoader(os.getenv("PDF_PATH"))
    documents = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    splits = text_splitter.split_documents(documents)
    if not splits:
        raise SystemExit(0)
    return splits


def store_embeddings(documents):
    embeddings = OpenAIEmbeddings(model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"))
    store = PGVector(
        embeddings=embeddings,
        collection_name=os.getenv("PG_VECTOR_COLLECTION_NAME"),
        connection=os.getenv("DATABASE_URL"),
        use_jsonb=True,
    )
    ids = [f"doc-{i}" for i in range(len(documents))]
    store.add_documents(documents=documents, ids=ids)
    print(f"{len(documents)} chunks salvos no banco.")
    return store

if __name__ == "__main__":
    documents = ingest_pdf()
    store = store_embeddings(documents)



    """
    print(f"{len(embeddings)} embeddings, cada um com {len(embeddings[0])} dimensões")
    for i, vetor in enumerate(embeddings[:3]):  # só os 3 primeiros
        print(f"Chunk {i+1}: {vetor[:5]} ...")  # só os 5 primeiros números
    """