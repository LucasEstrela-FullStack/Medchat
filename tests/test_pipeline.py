"""Pipeline, prompt, embedding, and Flask route tests for MedChat."""

from __future__ import annotations

from pathlib import Path

import pytest


EXPECTED_SYSTEM_PROMPT = (
    "Você é um assistente médico para tarefas de resposta a perguntas. "
    "Utilize o seguinte contexto recuperado para responder à pergunta. "
    "Se você não souber a resposta, diga que não sabe. "
    "Use no máximo três frases para manter a resposta concisa."
)


def _escape_pdf_text(text: str) -> str:
    """Escape characters that have special meaning inside PDF literal strings."""
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _write_minimal_pdf(path: Path, text: str) -> Path:
    """Write a valid single-page PDF using Helvetica Type1 font and a valid xref table."""
    lines = text.splitlines() or [text]
    stream_ops = ["BT", "/F1 12 Tf", "72 720 Td", "14 TL"]
    for idx, line in enumerate(lines):
        escaped = _escape_pdf_text(line)
        if idx == 0:
            stream_ops.append(f"({escaped}) Tj")
        else:
            stream_ops.append(f"T* ({escaped}) Tj")
    stream_ops.append("ET")
    stream_bytes = "\n".join(stream_ops).encode("latin-1")

    objects: list[bytes] = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n"
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\n"
            b"endobj\n"
        ),
        (
            b"4 0 obj\n"
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica "
            b"/Encoding /WinAnsiEncoding >>\n"
            b"endobj\n"
        ),
        (
            f"5 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
            + stream_bytes
            + b"\nendstream\nendobj\n"
        ),
    ]

    buffer = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj in objects:
        offsets.append(len(buffer))
        buffer.extend(obj)

    xref_offset = len(buffer)
    buffer.extend(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    buffer.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        buffer.extend(f"{offset:010d} 00000 n \n".encode("ascii"))

    buffer.extend(
        (
            f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\n"
            f"startxref\n{xref_offset}\n%%EOF\n"
        ).encode("ascii")
    )
    path.write_bytes(bytes(buffer))
    return path


def test_load_and_split_pdf(tmp_path: Path) -> None:
    """Verify PDF loading error on empty dir, metadata filtering, and chunking bounds."""
    from src.helper import filter_to_minimal_docs, load_pdf_file, text_split

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError):
        load_pdf_file(empty_dir)

    pdf_dir = tmp_path / "docs"
    pdf_dir.mkdir()
    sample_text = "\n".join(
        [
            "Febre alta pode indicar infeccao viral ou bacteriana e requer avaliacao clinica.",
            "Hidratacao adequada e repouso auxiliam na recuperacao de quadros febris leves.",
            "Sinais de alerta incluem rigidez de nuca, confusao mental e falta de ar persistente.",
            "Pacientes com febre prolongada acima de tres dias devem procurar atendimento medico.",
            "O uso de antitermicos deve seguir orientacao profissional e dosagem segura.",
        ]
    )
    pdf_path = _write_minimal_pdf(pdf_dir / "guia_medico.pdf", sample_text)

    loaded_docs = load_pdf_file(pdf_dir)
    assert len(loaded_docs) == 1
    assert "Febre alta" in loaded_docs[0].page_content

    minimal_docs = filter_to_minimal_docs(loaded_docs)
    assert len(minimal_docs) == len(loaded_docs)
    for doc in minimal_docs:
        assert set(doc.metadata.keys()) == {"source", "page"}
        assert doc.metadata["source"].endswith(pdf_path.name)
        assert doc.metadata["page"] == 0

    chunks = text_split(minimal_docs, chunk_size=200, chunk_overlap=20)
    assert len(chunks) > 1
    assert all(len(chunk.page_content) <= 200 for chunk in chunks)


def test_prompt_template() -> None:
    """Verify exact Portuguese system prompt and {context}/{input} placeholders."""
    from src.prompt import SYSTEM_PROMPT, build_prompt

    assert EXPECTED_SYSTEM_PROMPT in SYSTEM_PROMPT

    prompt = build_prompt()
    assert set(prompt.input_variables) == {"context", "input"}

    templates = [message.prompt.template for message in prompt.messages]
    assert any("{context}" in template for template in templates)
    assert any("{input}" in template for template in templates)

    formatted = prompt.format_messages(
        context="Contexto clinico de exemplo.",
        input="Quais os sinais de alerta da febre?",
    )
    assert len(formatted) == 2
    assert EXPECTED_SYSTEM_PROMPT in formatted[0].content
    assert "Contexto clinico de exemplo." in formatted[0].content
    assert formatted[1].content == "Quais os sinais de alerta da febre?"


def test_embeddings_dimension(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify default multilingual HuggingFace model produces 384-dimensional vectors."""
    from src.helper import (
        EMBEDDING_DIMENSION,
        EMBEDDING_MODEL_NAME,
        download_hugging_face_embeddings,
    )

    expected_model = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    monkeypatch.delenv("EMBEDDING_MODEL", raising=False)

    assert EMBEDDING_MODEL_NAME == expected_model
    assert EMBEDDING_DIMENSION == 384

    embeddings = download_hugging_face_embeddings()
    assert embeddings.model_name == expected_model

    vector = embeddings.embed_query("febre alta")
    assert len(vector) == EMBEDDING_DIMENSION == 384


def test_filter_to_minimal_docs_sanitizes_null_metadata() -> None:
    """Verify filter_to_minimal_docs omits null pages, coerces numeric pages, and drops None."""
    from langchain_core.documents import Document

    from src.helper import filter_to_minimal_docs

    docs = [
        Document(
            page_content="Trecho sem pagina.",
            metadata={"source": "data/manual.pdf", "page": None, "author": "ignored"},
        ),
        Document(
            page_content="Trecho com pagina numerica em string.",
            metadata={"source": r"C:\docs\guia.pdf", "page": "11", "extra": None},
        ),
        Document(
            page_content="Trecho com pagina float inteira e source nulo.",
            metadata={"source": None, "page": 4.0},
        ),
        Document(
            page_content="Trecho sem chaves de metadados.",
            metadata={},
        ),
    ]

    result = filter_to_minimal_docs(docs)

    assert len(result) == 4
    assert result[0].metadata == {"source": "data/manual.pdf"}
    assert "page" not in result[0].metadata

    assert result[1].metadata == {"source": r"C:\docs\guia.pdf", "page": 11}
    assert isinstance(result[1].metadata["page"], int)

    assert result[2].metadata == {"source": "", "page": 4}
    assert isinstance(result[2].metadata["page"], int)

    assert result[3].metadata == {"source": ""}
    assert all(
        value is not None for doc in result for value in doc.metadata.values()
    )


def test_build_chunk_ids_deterministic_and_distinct() -> None:
    """Verify build_chunk_ids is stable across runs and distinct per chunk."""
    from langchain_core.documents import Document

    from src.helper import build_chunk_ids

    chunks = [
        Document(page_content="Febre alta requer avaliacao.", metadata={"source": "manual.pdf", "page": 0}),
        Document(page_content="Febre alta requer avaliacao.", metadata={"source": "manual.pdf", "page": 0}),
        Document(page_content="Hidratacao ajuda na recuperacao.", metadata={"source": "manual.pdf", "page": 1}),
        Document(page_content="Hidratacao ajuda na recuperacao.", metadata={"source": "outro.pdf"}),
    ]

    first_ids = build_chunk_ids(chunks)
    second_ids = build_chunk_ids(chunks)

    assert first_ids == second_ids
    assert len(first_ids) == len(chunks)
    assert len(set(first_ids)) == len(chunks)
    assert all(len(chunk_id) == 32 for chunk_id in first_ids)


def test_extract_sources_normalizes_and_deduplicates() -> None:
    """Verify extract_sources returns basename-only, 1-indexed, deduplicated citations."""
    from langchain_core.documents import Document

    from app import extract_sources

    docs = [
        Document(
            page_content="A",
            metadata={"source": r"C:\Users\lucas\data\manual.pdf", "page": 11},
        ),
        Document(
            page_content="B",
            metadata={"source": "data/manual.pdf", "page": "11"},
        ),
        Document(
            page_content="C",
            metadata={"source": "/var/app/data/protocolo.pdf", "page": 0},
        ),
        Document(
            page_content="D",
            metadata={"source": "data/resumo.pdf"},
        ),
        Document(
            page_content="E",
            metadata={"source": None, "page": 2},
        ),
    ]

    sources = extract_sources(docs)

    assert sources == [
        {"source": "manual.pdf", "page": 12},
        {"source": "protocolo.pdf", "page": 1},
        {"source": "resumo.pdf"},
    ]


def test_flask_routes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify /, /health, and /get routes including plain text, JSON citations, and 503 state."""
    from langchain_core.documents import Document

    import app as flask_app_module

    class FakeChain:
        def __init__(self, answer: str, docs: list[Document]) -> None:
            self.answer = answer
            self.docs = docs
            self.calls: list[dict[str, str]] = []

        def invoke(self, payload: dict[str, str]) -> dict[str, object]:
            self.calls.append(payload)
            return {
                "answer": self.answer,
                "sources": flask_app_module.extract_sources(self.docs),
            }

    flask_app = flask_app_module.app
    fake_answer = "Febre alta persistente requer avaliacao medica."
    fake_docs = [
        Document(page_content="Chunk 1", metadata={"source": r"data\manual.pdf", "page": 11}),
        Document(page_content="Chunk 2", metadata={"source": "data/manual.pdf", "page": 11}),
    ]
    fake_chain = FakeChain(fake_answer, fake_docs)

    monkeypatch.setitem(flask_app.config, "TESTING", True)
    monkeypatch.setitem(flask_app.config, "RAG_CHAIN", fake_chain)

    client = flask_app.test_client()

    home_resp = client.get("/")
    assert home_resp.status_code == 200
    assert "MedChat" in home_resp.get_data(as_text=True)

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.get_json() == {"status": "ok"}

    empty_resp = client.post("/get", data={"msg": "   "})
    assert empty_resp.status_code == 400

    valid_resp = client.post("/get", data={"msg": "O que fazer em caso de febre alta?"})
    assert valid_resp.status_code == 200
    assert valid_resp.get_data(as_text=True) == fake_answer
    assert fake_chain.calls == [{"input": "O que fazer em caso de febre alta?"}]

    json_resp = client.post(
        "/get",
        data={"msg": "O que fazer em caso de febre alta?"},
        headers={"Accept": "application/json"},
    )
    assert json_resp.status_code == 200
    assert json_resp.is_json
    assert json_resp.get_json() == {
        "answer": fake_answer,
        "sources": [{"source": "manual.pdf", "page": 12}],
    }

    monkeypatch.setitem(flask_app.config, "RAG_CHAIN", None)
    monkeypatch.delenv("PINECONE_API_KEY", raising=False)
    unavailable_resp = client.post("/get", data={"msg": "O que fazer em caso de febre alta?"})
    assert unavailable_resp.status_code == 503


def test_release_artifacts_structure() -> None:
    """Verify LICENSE, GitHub Actions CI workflow, and Dockerfile production config."""
    import yaml

    repo_root = Path(__file__).resolve().parent.parent

    license_path = repo_root / "LICENSE"
    assert license_path.is_file()
    license_text = license_path.read_text(encoding="utf-8")
    assert "MIT License" in license_text
    assert "Permission is hereby granted, free of charge" in license_text

    ci_path = repo_root / ".github" / "workflows" / "ci.yml"
    assert ci_path.is_file()
    ci_config = yaml.safe_load(ci_path.read_text(encoding="utf-8"))
    assert isinstance(ci_config, dict)
    assert "jobs" in ci_config and "test" in ci_config["jobs"]

    dockerfile_text = (repo_root / "Dockerfile").read_text(encoding="utf-8")
    assert "gunicorn" in dockerfile_text
    healthcheck_lines = [
        line for line in dockerfile_text.splitlines() if "HEALTHCHECK" in line or "/health" in line
    ]
    assert any("PORT" in line for line in healthcheck_lines)
