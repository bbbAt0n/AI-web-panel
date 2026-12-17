"""Синхронизация модели Open WebUI RAG-функции с текущей политикой model_policy.json."""

from __future__ import annotations

import json
import os
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
POLICY_PATH = ROOT / "backend" / "ai_web_panel" / "model_policy.json"


def sync_rag_function(
    base_url: str | None = None,
    api_key: str | None = None,
    function_id: str = "rag_lab",
) -> dict:
    policy = json.loads(POLICY_PATH.read_text(encoding="utf-8"))
    target_url = (base_url or os.getenv("OPENWEBUI_BASE_URL", "http://127.0.0.1:3000")).rstrip("/")
    token = api_key or os.getenv("OPENWEBUI_API_KEY", "")
    if not token:
        raise RuntimeError("Укажите переменную окружения OPENWEBUI_API_KEY.")

    headers = {"Authorization": f"Bearer {token}"}
    with httpx.Client(base_url=target_url, headers=headers, trust_env=False, timeout=30) as client:
        current = client.get(f"/api/v1/functions/id/{function_id}")
        current.raise_for_status()
        func = current.json()
        form = {
            "id": func["id"],
            "name": func["name"],
            "content": func["content"],
            "meta": {
                **func.get("meta", {}),
                "description": (
                    f"Локальный pgvector RAG (LLM: {policy['model']}, "
                    f"embeddings: {policy['embedding_model']})."
                ),
            },
        }
        updated = client.post(f"/api/v1/functions/id/{function_id}/update", json=form)
        updated.raise_for_status()
        return updated.json()


if __name__ == "__main__":
    result = sync_rag_function()
    print(f"Обновлена RAG-функция: {result.get('id', 'rag_lab')}")
