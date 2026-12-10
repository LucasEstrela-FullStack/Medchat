"""Utilities for PDF ingestion, document normalization, chunking, and embeddings."""

from collections.abc import Sequence
import hashlib
import os
from pathlib import Path
from typing import Any, Final

from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

EMBEDDING_MODEL_NAME: Final[str] = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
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


def _normalize_page(raw_page: Any) -> int | float | str:
    """Normalize non-null page metadata, coercing numeric values to int."""
    if isinstance(raw_page, bool):
        return str(raw_page)
    if isinstance(raw_page, int):
        return raw_page
    if isinstance(raw_page, float):
        return int(raw_page) if raw_page.is_integer() else raw_page
    if isinstance(raw_page, str):
        stripped = raw_page.strip()
        try:
            return int(stripped)
        except ValueError:
            return raw_page
    return str(raw_page)


def filter_to_minimal_docs(docs: Sequence[Document]) -> list[Document]:
    """Strip non-essential metadata from loaded documents.

    Keeps only the page content along with ``source`` (always a string) and
    optional ``page`` metadata (included only when present and non-``None``,
    coerced to ``int`` when numeric) so Pinecone never receives ``None`` values.

    Args:
        docs: Raw LangChain documents produced by a document loader.

    Returns:
        New list of Document objects with Pinecone-safe minimal metadata.
    """
    minimal_docs: list[Document] = []
    for doc in docs:
        raw_source = doc.metadata.get("source")
        metadata: dict[str, int | float | str] = {
            "source": "" if raw_source is None else str(raw_source),
        }
        raw_page = doc.metadata.get("page")
        if raw_page is not None:
            metadata["page"] = _normalize_page(raw_page)

        minimal_docs.append(
            Document(
                page_content=doc.page_content,
                metadata=metadata,
            )
        )
    return minimal_docs


def build_chunk_ids(chunks: Sequence[Document]) -> list[str]:
    """Build deterministic 32-character SHA-256 IDs for document chunks.

    Each ID is derived from ``source``, ``page``, chunk index, and
    ``page_content`` so re-indexing the same PDFs produces stable IDs and
    upserts overwrite existing vectors rather than duplicating them.

    Args:
        chunks: Ordered sequence of chunked LangChain documents.

    Returns:
        List of 32-character lowercase hexadecimal SHA-256 digests aligned
        one-to-one with ``chunks``.
    """
    chunk_ids: list[str] = []
    for idx, chunk in enumerate(chunks):
        raw_source = chunk.metadata.get("source")
        source = "" if raw_source is None else str(raw_source)
        raw_page = chunk.metadata.get("page")
        page = "" if raw_page is None else str(raw_page)
        payload = f"{source}|{page}|{idx}|{chunk.page_content}"
        chunk_ids.append(hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32])
    return chunk_ids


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


def download_hugging_face_embeddings(
    model_name: str | None = None,
) -> HuggingFaceEmbeddings:
    """Initialize the local Sentence Transformers Hugging Face embedding model.

    Uses ``model_name`` when explicitly provided, otherwise falls back to the
    ``EMBEDDING_MODEL`` environment variable, and finally to
    :data:`EMBEDDING_MODEL_NAME`.

    Args:
        model_name: Optional Hugging Face model identifier overriding the
            ``EMBEDDING_MODEL`` environment variable and default model.

    Returns:
        Configured HuggingFaceEmbeddings instance producing 384-dim vectors by
        default.
    """
    explicit_model = model_name.strip() if model_name is not None else ""
    resolved_model = (
        explicit_model
        or os.getenv("EMBEDDING_MODEL", "").strip()
        or EMBEDDING_MODEL_NAME
    )
    return HuggingFaceEmbeddings(model_name=resolved_model)
