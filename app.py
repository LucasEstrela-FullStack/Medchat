"""Flask web application and LCEL RAG pipeline for MedChat."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import logging
import math
from operator import itemgetter
import os
from pathlib import Path
from typing import Any, Final, Protocol

from dotenv import load_dotenv
from flask import Flask, Response, jsonify, render_template, request
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import (
    Runnable,
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough,
)
from langchain_ollama import ChatOllama
from langchain_pinecone import PineconeVectorStore

from src.helper import download_hugging_face_embeddings
from src.prompt import build_prompt

load_dotenv()

logger = logging.getLogger(__name__)

PLACEHOLDER_API_KEY: Final[str] = "your_pinecone_api_key_here"
DEFAULT_INDEX_NAME: Final[str] = "medchat"
DEFAULT_OLLAMA_MODEL: Final[str] = "qwen2.5:3b"
DEFAULT_OLLAMA_BASE_URL: Final[str] = "http://localhost:11434"
DEFAULT_PORT: Final[int] = 8080
RETRIEVER_TOP_K: Final[int] = 3
LLM_TEMPERATURE: Final[float] = 0.2

EMPTY_QUESTION_ERROR: Final[str] = "Digite uma pergunta médica."
BACKEND_FAILURE_ERROR: Final[str] = (
    "Não foi possível processar sua pergunta no momento. "
    "Verifique se o Ollama e o Pinecone estão disponíveis e tente novamente."
)


class RagChainProtocol(Protocol):
    """Structural interface satisfied by LangChain runnables and test doubles."""

    def invoke(self, input: Any, *args: Any, **kwargs: Any) -> Any:
        """Execute the RAG pipeline for a user question payload."""


app = Flask(__name__)
app.config["RAG_CHAIN"] = None


def _get_env_or_default(name: str, default: str) -> str:
    """Return a stripped environment variable value or its fallback default."""
    value = os.getenv(name, "").strip()
    return value or default


def _extract_question(payload: str | Mapping[str, Any]) -> str:
    """Extract the query text from either a dict payload or a plain string."""
    if isinstance(payload, Mapping):
        return str(payload.get("input", ""))
    return str(payload)


def _extract_message() -> str:
    """Read and normalize the incoming chat message from form data or JSON."""
    raw_msg: Any = request.form.get("msg")
    if raw_msg is None:
        json_payload = request.get_json(silent=True)
        if isinstance(json_payload, Mapping):
            raw_msg = json_payload.get("msg")
    if not isinstance(raw_msg, str):
        return ""
    return raw_msg.strip()


def _parse_page_number(raw_page: Any) -> int | None:
    """Convert a 0-indexed page metadata value into a 1-indexed human page number."""
    if raw_page is None or isinstance(raw_page, bool):
        return None

    page_index: int
    if isinstance(raw_page, int):
        page_index = raw_page
    elif isinstance(raw_page, float):
        if not math.isfinite(raw_page) or not raw_page.is_integer():
            return None
        page_index = int(raw_page)
    elif isinstance(raw_page, str):
        stripped = raw_page.strip()
        if not stripped:
            return None
        try:
            page_index = int(stripped)
        except ValueError:
            try:
                parsed_float = float(stripped)
            except ValueError:
                return None
            if not math.isfinite(parsed_float) or not parsed_float.is_integer():
                return None
            page_index = int(parsed_float)
    else:
        return None

    if page_index < 0:
        return None
    return page_index + 1


def extract_sources(docs: Sequence[Document]) -> list[dict[str, Any]]:
    """Extract deduplicated, client-safe source citations preserving retrieval order."""
    sources: list[dict[str, Any]] = []
    seen: set[tuple[str, int | None]] = set()

    for doc in docs:
        metadata = doc.metadata if isinstance(doc.metadata, Mapping) else {}
        raw_source = metadata.get("source")
        source_raw = str(raw_source).strip() if raw_source is not None else ""
        if not source_raw:
            continue

        source_name = Path(source_raw.replace("\\", "/")).name.strip()
        if not source_name:
            continue

        page = _parse_page_number(metadata.get("page"))
        dedup_key = (source_name, page)
        if dedup_key in seen:
            continue
        seen.add(dedup_key)

        citation: dict[str, Any] = {"source": source_name}
        if page is not None:
            citation["page"] = page
        sources.append(citation)

    return sources


def _extract_response_payload(result: Any) -> tuple[str, list[dict[str, Any]]]:
    """Normalize a chain result into an answer string and citation list."""
    if isinstance(result, Mapping) and "answer" in result:
        answer = str(result["answer"])
        raw_sources = result.get("sources")
        sources: list[dict[str, Any]] = []
        if isinstance(raw_sources, Sequence) and not isinstance(
            raw_sources, (str, bytes, bytearray)
        ):
            for item in raw_sources:
                if isinstance(item, Mapping):
                    sources.append(dict(item))
        return answer, sources
    return str(result), []


def _extract_answer(result: Any) -> str:
    """Normalize a chain result (plain string or mapping with 'answer') to text."""
    answer, _ = _extract_response_payload(result)
    return answer


def _prefers_json_response() -> bool:
    """Return whether the incoming request explicitly prefers a JSON response."""
    if request.headers.get("X-Response-Format", "").strip().lower() == "json":
        return True
    return request.accept_mimetypes.best == "application/json"


def format_docs(docs: Sequence[Document]) -> str:
    """Join retrieved document contents into a single context block."""
    return "\n\n".join(doc.page_content for doc in docs)


def build_rag_chain() -> Runnable[Any, dict[str, Any]]:
    """Build the pure LCEL retrieval-augmented generation chain.

    Reads Pinecone and Ollama settings from environment variables, validates
    ``PINECONE_API_KEY``, initializes the local Hugging Face embedding model,
    connects to the existing Pinecone index, and composes a single-retrieval
    LCEL chain returning both the generated answer and normalized sources.

    Returns:
        Configured LangChain Runnable returning
        ``{"answer": str, "sources": list[dict[str, Any]]}``.

    Raises:
        RuntimeError: If ``PINECONE_API_KEY`` is missing or still set to the
            example placeholder value.
    """
    api_key = os.getenv("PINECONE_API_KEY", "").strip()
    if not api_key or api_key == PLACEHOLDER_API_KEY:
        raise RuntimeError(
            "PINECONE_API_KEY não configurada ou ainda está com o valor de exemplo. "
            "Defina uma chave válida no arquivo .env ou nas variáveis de ambiente."
        )

    index_name = _get_env_or_default("PINECONE_INDEX_NAME", DEFAULT_INDEX_NAME)
    ollama_model = _get_env_or_default("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
    ollama_base_url = _get_env_or_default("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL)

    embeddings = download_hugging_face_embeddings()
    vector_store = PineconeVectorStore.from_existing_index(
        index_name=index_name,
        embedding=embeddings,
    )
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": RETRIEVER_TOP_K},
    )
    llm = ChatOllama(
        model=ollama_model,
        base_url=ollama_base_url,
        temperature=LLM_TEMPERATURE,
    )

    retrieve_step = RunnableLambda(_extract_question) | RunnableParallel(
        docs=retriever,
        input=RunnablePassthrough(),
    )
    answer_chain = (
        {
            "context": itemgetter("docs") | RunnableLambda(format_docs),
            "input": itemgetter("input"),
        }
        | build_prompt()
        | llm
        | StrOutputParser()
    )
    return retrieve_step | RunnableParallel(
        answer=answer_chain,
        sources=itemgetter("docs") | RunnableLambda(extract_sources),
    )


def get_rag_chain() -> RagChainProtocol:
    """Return the cached RAG chain from Flask config, building lazily if absent."""
    chain: RagChainProtocol | None = app.config.get("RAG_CHAIN")
    if chain is None:
        chain = build_rag_chain()
        app.config["RAG_CHAIN"] = chain
    return chain


@app.get("/")
def index() -> str:
    """Render the MedChat web chat interface."""
    return render_template("chat.html")


@app.get("/health")
def health() -> tuple[Response, int]:
    """Return application liveness status for health checks."""
    return jsonify({"status": "ok"}), 200


@app.post("/get")
def chat() -> tuple[Response | str, int]:
    """Process a user medical question via the RAG chain and return the answer."""
    question = _extract_message()
    if not question:
        return EMPTY_QUESTION_ERROR, 400

    try:
        result = get_rag_chain().invoke({"input": question})
    except RuntimeError as exc:
        logger.warning("Pipeline RAG indisponível: %s", exc)
        return str(exc), 503
    except Exception:
        logger.exception("Erro ao executar o pipeline RAG.")
        return BACKEND_FAILURE_ERROR, 502

    answer, sources = _extract_response_payload(result)
    if _prefers_json_response():
        return jsonify({"answer": answer, "sources": sources}), 200
    return answer, 200


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(_get_env_or_default("PORT", str(DEFAULT_PORT))),
        debug=os.getenv("FLASK_DEBUG") == "1",
    )
