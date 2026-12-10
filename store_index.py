"""Index local medical PDF documents into a Pinecone serverless vector store."""

import os
import sys
from typing import Final

from dotenv import load_dotenv
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

from src.helper import (
    EMBEDDING_DIMENSION,
    build_chunk_ids,
    download_hugging_face_embeddings,
    filter_to_minimal_docs,
    load_pdf_file,
    text_split,
)

PLACEHOLDER_API_KEY: Final[str] = "your_pinecone_api_key_here"
DEFAULT_INDEX_NAME: Final[str] = "medchat"
DEFAULT_CLOUD: Final[str] = "aws"
DEFAULT_REGION: Final[str] = "us-east-1"
DEFAULT_DATA_DIR: Final[str] = "data"


def _get_env_or_default(name: str, default: str) -> str:
    """Return a stripped environment variable value or its fallback default."""
    value = os.getenv(name, "").strip()
    return value or default


def main() -> int:
    """Load PDFs, generate embeddings, ensure Pinecone index, and upsert chunks.

    Returns:
        Process exit code (0 on success, 1 on configuration or I/O failure).
    """
    load_dotenv()

    api_key = os.getenv("PINECONE_API_KEY", "").strip()
    if not api_key or api_key == PLACEHOLDER_API_KEY:
        print(
            "Erro: PINECONE_API_KEY não configurada ou ainda está com o valor de exemplo. "
            "Defina uma chave válida no arquivo .env ou nas variáveis de ambiente.",
            file=sys.stderr,
        )
        return 1

    index_name = _get_env_or_default("PINECONE_INDEX_NAME", DEFAULT_INDEX_NAME)
    cloud = _get_env_or_default("PINECONE_CLOUD", DEFAULT_CLOUD)
    region = _get_env_or_default("PINECONE_REGION", DEFAULT_REGION)
    data_dir = _get_env_or_default("DATA_DIR", DEFAULT_DATA_DIR)

    try:
        extracted_data = load_pdf_file(data_dir)
    except FileNotFoundError as exc:
        print(f"Erro ao carregar PDFs: {exc}", file=sys.stderr)
        return 1

    minimal_docs = filter_to_minimal_docs(extracted_data)
    text_chunks = text_split(minimal_docs)
    chunk_ids = build_chunk_ids(text_chunks)
    embeddings = download_hugging_face_embeddings()

    pc = Pinecone(api_key=api_key)
    if not pc.has_index(index_name):
        pc.create_index(
            name=index_name,
            dimension=EMBEDDING_DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(cloud=cloud, region=region),
        )

    PineconeVectorStore.from_documents(
        documents=text_chunks,
        index_name=index_name,
        embedding=embeddings,
        ids=chunk_ids,
    )
    print(
        f"Indexação concluída: {len(text_chunks)} chunks enviados para o índice '{index_name}'."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
