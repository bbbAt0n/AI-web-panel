"""Модуль RAG: извлечение контекста (pgvector или локальные текстовые документы) и генерация ответа."""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
import time
from typing import Any

import requests

from .ollama import CHAT_MODEL, EMBED_MODEL, UPSTREAM

DEFAULT_DOCS_DIR = Path(__file__).resolve().parents[2] / "data" / "sample_docs"

DB_CONFIG = {
    "host": os.getenv("RAG_DB_HOST", "localhost"),
    "port": int(os.getenv("RAG_DB_PORT", "5432")),
    "dbname": os.getenv("RAG_DB_NAME", "ragdb"),
    "user": os.getenv("RAG_DB_USER", "raguser"),
    "password": os.getenv("RAG_DB_PASSWORD", ""),
}


@dataclass(frozen=True)
class DocumentChunk:
    title: str
    chunk_number: int
    content: str


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 80) -> list[str]:
    """Разбивает текст на перекрывающиеся фрагменты по границам слов."""
    clean = " ".join(text.split())
    if not clean:
        return []
    if len(clean) <= chunk_size:
        return [clean]
    chunks: list[str] = []
    start = 0
    while start < len(clean):
        end = min(len(clean), start + chunk_size)
        if end < len(clean):
            space = clean.rfind(" ", start, end)
            if space > start + chunk_size // 2:
                end = space
        chunks.append(clean[start:end].strip())
        if end >= len(clean):
            break
        start = max(start + 1, end - overlap)
    return chunks


def load_local_chunks(docs_dir: Path = DEFAULT_DOCS_DIR) -> list[DocumentChunk]:
    """Загружает .txt и .md файлы из каталога знаний."""
    if not docs_dir.is_dir():
        return []
    items: list[DocumentChunk] = []
    for path in sorted(docs_dir.iterdir()):
        if path.suffix.lower() not in {".txt", ".md"} or not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        for idx, chunk in enumerate(chunk_text(text)):
            items.append(DocumentChunk(title=path.name, chunk_number=idx, content=chunk))
    return items


def cosine_distance(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 1.0
    similarity = max(-1.0, min(1.0, dot / (norm_a * norm_b)))
    return 1.0 - similarity


def _lexical_distance(query: str, text: str) -> float:
    q_tokens = set(re.findall(r"[a-zа-яё0-9]+", query.lower()))
    t_tokens = set(re.findall(r"[a-zа-яё0-9]+", text.lower()))
    if not q_tokens or not t_tokens:
        return 1.0
    overlap = len(q_tokens & t_tokens)
    score = overlap / math.sqrt(len(q_tokens) * len(t_tokens))
    return round(1.0 - score, 4)


def get_embedding(
    text: str,
    *,
    ollama_url: str = UPSTREAM,
    embed_model: str = EMBED_MODEL,
) -> list[float]:
    response = requests.post(
        f"{ollama_url.rstrip('/')}/api/embed",
        json={"model": embed_model, "input": text},
        timeout=120,
    )
    response.raise_for_status()
    embeddings = response.json().get("embeddings") or []
    if not embeddings:
        raise RuntimeError("Ollama не вернула эмбеддинг")
    return embeddings[0]


def retrieve_pgvector(
    question: str,
    k: int = 5,
    *,
    db_config: dict[str, Any] | None = None,
    ollama_url: str = UPSTREAM,
    embed_model: str = EMBED_MODEL,
) -> list[tuple[str, int, str, float]]:
    import psycopg2

    embedding = get_embedding(question, ollama_url=ollama_url, embed_model=embed_model)
    embedding_str = "[" + ",".join(map(str, embedding)) + "]"
    cfg = db_config or DB_CONFIG
    with psycopg2.connect(**cfg) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    title,
                    chunk_number,
                    content,
                    embedding <=> %s::vector AS distance
                FROM documents
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (embedding_str, embedding_str, k),
            )
            return cur.fetchall()


def retrieve_local_context(
    question: str,
    k: int = 5,
    *,
    docs_dir: Path = DEFAULT_DOCS_DIR,
    use_embeddings: bool = True,
    ollama_url: str = UPSTREAM,
    embed_model: str = EMBED_MODEL,
) -> list[tuple[str, int, str, float]]:
    chunks = load_local_chunks(docs_dir)
    if not chunks:
        return []

    if use_embeddings:
        try:
            q_vec = get_embedding(question, ollama_url=ollama_url, embed_model=embed_model)
            c_vecs = [
                get_embedding(c.content, ollama_url=ollama_url, embed_model=embed_model)
                for c in chunks
            ]
            scored = [
                (c.title, c.chunk_number, c.content, round(cosine_distance(q_vec, v), 4))
                for c, v in zip(chunks, c_vecs)
            ]
            scored.sort(key=lambda row: row[3])
            return scored[:k]
        except Exception:
            pass

    scored = [
        (c.title, c.chunk_number, c.content, _lexical_distance(question, c.content))
        for c in chunks
    ]
    scored.sort(key=lambda row: row[3])
    return scored[:k]


def build_prompt(question: str, context_rows: list[tuple[str, int, str, float]]) -> tuple[str, str]:
    blocks = [
        f"[Источник: {title}, chunk={chunk_number}, distance={distance:.4f}]\n{content}"
        for title, chunk_number, content, distance in context_rows
    ]
    context = "\n\n".join(blocks)
    system = (
        "Ты RAG-ассистент по машинному обучению. "
        "Ответь на вопрос пользователя по-русски, двумя-четырьмя предложениями. "
        "Бери факты только из предоставленного контекста. "
        "Если ответа в контексте нет, ответь точно: "
        "'В предоставленном контексте ответа нет.' "
        "Не придумывай факты."
    )
    user = f"Контекст:\n{context}\n\nВопрос: {question}\n\nОтвет:"
    return system, user


def ask_ollama(
    system: str,
    user: str,
    *,
    ollama_url: str = UPSTREAM,
    chat_model: str = CHAT_MODEL,
) -> str:
    response = requests.post(
        f"{ollama_url.rstrip('/')}/api/chat",
        json={
            "model": chat_model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "think": False,
            "options": {"temperature": 0.1, "num_predict": 220},
        },
        timeout=300,
    )
    response.raise_for_status()
    return response.json()["message"]["content"]


def format_sources(
    context_rows: list[tuple[str, int, str, float]],
    include_excerpt: bool = False,
    excerpt_chars: int = 400,
) -> str:
    if not context_rows:
        return "Источники: ничего не найдено."
    lines = ["Источники:"]
    for i, (title, chunk_number, content, distance) in enumerate(context_rows, 1):
        lines.append(f"{i}. {title}, chunk={chunk_number}, distance={distance:.4f}")
        if include_excerpt:
            excerpt = " ".join(str(content).split())
            if len(excerpt) > excerpt_chars:
                excerpt = excerpt[:excerpt_chars].rstrip() + "…"
            lines.append(f"   {excerpt}")
    return "\n".join(lines)


def format_rag_reply(result: dict[str, Any], include_excerpt: bool = False) -> str:
    answer = (result.get("answer") or "").strip()
    sources = format_sources(result.get("context") or [], include_excerpt=include_excerpt)
    elapsed = result.get("time")
    footer = f"{sources}\n\nВремя: {elapsed:.2f} сек." if elapsed is not None else sources
    return footer if not answer else f"{answer}\n\n{footer}"


def rag_answer(
    question: str,
    k: int = 5,
    *,
    docs_dir: Path = DEFAULT_DOCS_DIR,
    use_pgvector: bool = False,
    ollama_url: str = UPSTREAM,
    chat_model: str = CHAT_MODEL,
    embed_model: str = EMBED_MODEL,
) -> dict[str, Any]:
    started = time.perf_counter()
    if use_pgvector:
        context_rows = retrieve_pgvector(
            question, k=k, ollama_url=ollama_url, embed_model=embed_model
        )
    else:
        context_rows = retrieve_local_context(
            question, k=k, docs_dir=docs_dir, ollama_url=ollama_url, embed_model=embed_model
        )
    system, user = build_prompt(question, context_rows)
    answer = ask_ollama(system, user, ollama_url=ollama_url, chat_model=chat_model)
    elapsed = time.perf_counter() - started
    return {
        "question": question,
        "answer": answer,
        "context": context_rows,
        "time": elapsed,
    }


class RagService:
    """Асинхронная обёртка RAG для FastAPI-маршрутов."""

    def __init__(self, runtime=None, docs_dir: Path = DEFAULT_DOCS_DIR):
        self.runtime = runtime
        self.docs_dir = docs_dir

    async def query(self, question: str, top_k: int = 4) -> dict[str, Any]:
        started = time.perf_counter()
        rows: list[tuple[str, int, str, float]] = []
        chunks = load_local_chunks(self.docs_dir)
        if chunks and self.runtime is not None:
            try:
                q_vec = (await self.runtime.embed(question))[0]
                c_vecs = await self.runtime.embed([c.content for c in chunks])
                scored = [
                    (c.title, c.chunk_number, c.content, round(cosine_distance(q_vec, v), 4))
                    for c, v in zip(chunks, c_vecs)
                ]
                scored.sort(key=lambda r: r[3])
                rows = scored[:top_k]
            except Exception:
                rows = retrieve_local_context(
                    question, k=top_k, docs_dir=self.docs_dir, use_embeddings=False
                )
        else:
            rows = retrieve_local_context(
                question, k=top_k, docs_dir=self.docs_dir, use_embeddings=False
            )

        system, user = build_prompt(question, rows)
        if self.runtime is not None:
            try:
                reply = await self.runtime.chat(
                    [{"role": "system", "content": system}, {"role": "user", "content": user}],
                    temperature=0.1,
                )
                answer = reply.get("message", {}).get("content", "").strip()
            except Exception:
                answer = rows[0][2] if rows else "В предоставленном контексте ответа нет."
        else:
            answer = rows[0][2] if rows else "В предоставленном контексте ответа нет."

        return {
            "question": question,
            "answer": answer,
            "sources": [
                {
                    "title": title,
                    "chunk": chunk_no,
                    "distance": distance,
                    "excerpt": content[:280],
                }
                for title, chunk_no, content, distance in rows
            ],
            "elapsed_ms": round((time.perf_counter() - started) * 1000),
        }
