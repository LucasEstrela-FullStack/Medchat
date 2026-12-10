"""Utilities for PDF ingestion, document normalization, chunking, and embeddings."""

from pathlib import Path
from typing import Final

from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

EMBEDDING_MODEL_NAME: Final[str] = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION: Final[int] = 384


def load_pdf_file(data_dir: str | Path) -> list[Document]:
    """Load all PDF documents from a local directory.

    Validates that the target directory exists and contains at least one PDF
    file before loading pages with PyPDFLoader.

    Args:
        data_dir: Path to the directory containing PDF files.

    Returns:
        List of extracted LangChain Document objects, one per PDF page.

    Raises:
        FileNotFoundError: If the directory does not exist, is not a directory,
            or does not contain any ``*.pdf`` files.
    """
    directory = Path(data_dir)
    if not directory.exists() or not directory.is_dir():
        raise FileNotFoundError(
            f"Diretório de documentos não encontrado: '{directory}'."
        )

    if not any(directory.glob("*.pdf")):
        raise FileNotFoundError(
            f"Nenhum arquivo PDF (*.pdf) encontrado no diretório '{directory}'."
        )

    loader = DirectoryLoader(
        str(directory),
        glob="*.pdf",
        loader_cls=PyPDFLoader,
    )
    return loader.load()


def filter_to_minimal_docs(docs: list[Document]) -> list[Document]:
    """Strip non-essential metadata from loaded documents.

    Keeps only the page content along with ``source`` and ``page`` metadata
    fields so vector store payloads stay compact and consistent.

    Args:
        docs: Raw LangChain documents produced by a document loader.

    Returns:
        New list of Document objects with minimal metadata.
    """
    return [
        Document(
            page_content=doc.page_content,
            metadata={
                "source": doc.metadata.get("source", ""),
                "page": doc.metadata.get("page"),
            },
        )
        for doc in docs
    ]


def text_split(
    extracted_data: list[Document],
    chunk_size: int = 500,
    chunk_overlap: int = 20,
) -> list[Document]:
    """Split documents into overlapping text chunks for embedding.

    Args:
        extracted_data: Documents to split.
        chunk_size: Maximum character length per chunk. Defaults to 500.
        chunk_overlap: Character overlap between adjacent chunks. Defaults to 20.

    Returns:
        List of chunked Document objects preserving metadata.

    Raises:
        ValueError: If ``chunk_size`` is not positive or ``chunk_overlap`` is
            negative or greater than or equal to ``chunk_size``.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size deve ser maior que zero.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap deve estar entre 0 e chunk_size - 1.")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return text_splitter.split_documents(extracted_data)


def download_hugging_face_embeddings() -> HuggingFaceEmbeddings:
    """Initialize the local Sentence Transformers Hugging Face embedding model.

    Returns:
        Configured HuggingFaceEmbeddings instance producing 384-dim vectors.
    """
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
