"""Клиент управления локальным экземпляром Ollama."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

import httpx

from .errors import PanelError

UPSTREAM = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
POLICY = json.loads(Path(__file__).with_name("model_policy.json").read_text(encoding="utf-8"))
CHAT_MODEL = POLICY["model"]
EMBED_MODEL = POLICY["embedding_model"]
DEFAULT_CONTEXT = POLICY["default_context"]
MAX_CONTEXT = POLICY["max_context"]
CHAT_MODELS = frozenset({CHAT_MODEL})
RETIRED_CHAT_MODELS = frozenset(POLICY.get("retired_models", []))
MANAGED_MODELS = CHAT_MODELS | RETIRED_CHAT_MODELS | {EMBED_MODEL}


def context_size(requested: int | None = None) -> int:
    if requested is None:
        return DEFAULT_CONTEXT
    if type(requested) is not int or not 1024 <= requested <= MAX_CONTEXT:
        raise PanelError(
            "invalid_context",
            f"Use num_ctx between 1024 and {MAX_CONTEXT}.",
            422,
        )
    return requested


class Ollama:
    """Асинхронный клиент для локального API Ollama."""

    def __init__(self, client: httpx.AsyncClient | None = None, base_url: str = UPSTREAM):
        self.base_url = base_url.rstrip("/")
        self.client = client or httpx.AsyncClient(
            base_url=self.base_url,
            trust_env=False,
            timeout=httpx.Timeout(600, connect=10),
        )

    async def residents(self) -> list[dict]:
        response = await self.client.get("/api/ps")
        response.raise_for_status()
        return response.json().get("models", [])

    async def tags(self) -> list[dict]:
        response = await self.client.get("/api/tags")
        response.raise_for_status()
        return response.json().get("models", [])

    async def chat(
        self,
        messages: list[dict],
        model: str = CHAT_MODEL,
        *,
        temperature: float = 0.6,
        num_ctx: int | None = None,
        think: bool = False,
    ) -> dict:
        payload = {
            "model": model,
            "messages": messages,
            "stream": False,
            "think": think,
            "options": {
                "num_ctx": context_size(num_ctx),
                "temperature": temperature,
            },
        }
        response = await self.client.post("/api/chat", json=payload, timeout=300)
        response.raise_for_status()
        return response.json()

    async def embed(self, text: str | list[str], model: str = EMBED_MODEL) -> list[list[float]]:
        response = await self.client.post(
            "/api/embed",
            json={"model": model, "input": text},
            timeout=120,
        )
        response.raise_for_status()
        embeddings = response.json().get("embeddings") or []
        if not embeddings:
            raise PanelError("embed_failed", "Ollama returned empty embeddings.", 502)
        return embeddings

    async def unload(self, model: str) -> None:
        if model not in MANAGED_MODELS:
            raise PanelError(
                "ownership_conflict",
                "Unrecognized resident model.",
                409,
            )
        path = "/api/embed" if model == EMBED_MODEL else "/api/generate"
        payload: dict = {"model": model, "keep_alive": 0}
        payload.update({"input": ""} if path.endswith("embed") else {"stream": False})
        response = await self.client.post(path, json=payload, timeout=60)
        response.raise_for_status()
        for _ in range(60):
            if not any(
                item.get("name", item.get("model")) == model
                for item in await self.residents()
            ):
                return
            await asyncio.sleep(0.25)
        raise PanelError(
            "unload_timeout",
            f"{model} remained resident after graceful unload.",
            503,
        )

    async def restore(self, context: int | None, model: str = CHAT_MODEL) -> dict:
        if model not in CHAT_MODELS:
            raise PanelError("unmanaged_model", "Unknown chat model.", 409)
        payload = {
            "model": model,
            "stream": False,
            "think": False,
            "options": {"num_ctx": context_size(context)},
        }
        response = await self.client.post("/api/generate", json=payload, timeout=180)
        response.raise_for_status()
        if not any(
            item.get("name", item.get("model")) == model
            for item in await self.residents()
        ):
            raise PanelError(
                "restore_failed",
                "Ollama did not confirm restored LLM residency.",
                503,
            )
        return response.json()
