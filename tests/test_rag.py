"""Тесты для Лабораторной работы 2: RAG-поиск по контексту и форматирование источников."""

from fastapi.testclient import TestClient

from ai_web_panel.gateway import create_gateway
from ai_web_panel.rag import (
    DEFAULT_DOCS_DIR,
    build_prompt,
    chunk_text,
    cosine_distance,
    format_rag_reply,
    retrieve_local_context,
)


class StubRagOllama:
    async def tags(self):
        return []

    async def embed(self, text):
        items = [text] if isinstance(text, str) else text
        vectors = []
        for item in items:
            low = item.lower()
            vectors.append([
                1.0 if "rag" in low or "вектор" in low or "pgvector" in low else 0.1,
                1.0 if "yolo" in low or "детекц" in low else 0.1,
                0.2,
            ])
        return vectors

    async def chat(self, messages, **kwargs):
        return {"message": {"content": "RAG объединяет векторный поиск pgvector и генерацию LLM."}}


def test_chunk_text_and_cosine_distance():
    text = " ".join(f"слово{i}" for i in range(120))
    chunks = chunk_text(text, chunk_size=120, overlap=20)
    assert len(chunks) > 2
    assert all(len(c) <= 130 for c in chunks)

    assert round(cosine_distance([1.0, 0.0], [1.0, 0.0]), 5) == 0.0
    assert round(cosine_distance([1.0, 0.0], [0.0, 1.0]), 5) == 1.0


def test_local_retrieval_and_prompt_formatting():
    rows = retrieve_local_context(
        "Как работает pgvector и чанкинг в RAG?",
        k=2,
        docs_dir=DEFAULT_DOCS_DIR,
        use_embeddings=False,
    )
    assert len(rows) == 2
    assert rows[0][0] == "02_rag_architecture.txt"

    system, user = build_prompt("Что такое RAG?", rows)
    assert "RAG-ассистент" in system
    assert "02_rag_architecture.txt" in user

    formatted = format_rag_reply(
        {"answer": "Ответ из контекста.", "context": rows, "time": 0.42},
        include_excerpt=True,
    )
    assert "Источники:" in formatted
    assert "Время: 0.42 сек." in formatted


def test_rag_endpoint_with_mock_ollama():
    client = TestClient(create_gateway(runtime=StubRagOllama()))
    resp = client.post("/api/rag/query", json={"question": "Что такое RAG?", "top_k": 2})
    assert resp.status_code == 200
    data = resp.json()
    assert "RAG" in data["answer"]
    assert len(data["sources"]) == 2
    assert data["sources"][0]["title"] == "02_rag_architecture.txt"
