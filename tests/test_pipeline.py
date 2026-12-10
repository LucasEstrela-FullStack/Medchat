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


def test_embeddings_dimension() -> None:
    """Verify HuggingFace embedding model produces 384-dimensional vectors."""
    from src.helper import EMBEDDING_DIMENSION, download_hugging_face_embeddings

    assert EMBEDDING_DIMENSION == 384
    embeddings = download_hugging_face_embeddings()
    vector = embeddings.embed_query("febre alta")
    assert len(vector) == EMBEDDING_DIMENSION == 384


def test_flask_routes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify /, /health, and /get routes including empty input, fake chain, and 503 state."""
    import app as flask_app_module

    class FakeChain:
        def __init__(self, answer: str) -> None:
            self.answer = answer
            self.calls: list[dict[str, str]] = []

        def invoke(self, payload: dict[str, str]) -> dict[str, str]:
            self.calls.append(payload)
            return {"answer": self.answer}

    flask_app = flask_app_module.app
    fake_answer = "Febre alta persistente requer avaliacao medica."
    fake_chain = FakeChain(fake_answer)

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
    assert fake_answer in valid_resp.get_data(as_text=True)
    assert fake_chain.calls == [{"input": "O que fazer em caso de febre alta?"}]

    monkeypatch.setitem(flask_app.config, "RAG_CHAIN", None)
    monkeypatch.delenv("PINECONE_API_KEY", raising=False)
    unavailable_resp = client.post("/get", data={"msg": "O que fazer em caso de febre alta?"})
    assert unavailable_resp.status_code == 503
