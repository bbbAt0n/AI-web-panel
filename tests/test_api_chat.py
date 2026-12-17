"""Тесты для Лабораторной работы 1: FastAPI-шлюз, клиент Ollama и маршруты чата."""

import httpx
from fastapi.testclient import TestClient

from ai_web_panel.errors import PanelError
from ai_web_panel.gateway import create_gateway
from ai_web_panel.ollama import CHAT_MODEL, Ollama, context_size


class StubOllama:
    def __init__(self, online: bool = True):
        self.online = online
        self.calls = []

    async def tags(self):
        if not self.online:
            raise RuntimeError("offline")
        return [{"name": CHAT_MODEL}, {"name": "qwen3-embedding:4b"}]

    async def chat(self, messages, model=CHAT_MODEL, **kwargs):
        self.calls.append((messages, model, kwargs))
        return {
            "model": model,
            "message": {"role": "assistant", "content": "Привет! Локальная модель готова."},
        }


def test_context_size_validation():
    assert context_size() == 16384
    assert context_size(8192) == 8192
    for invalid in (512, 999999, "16384"):
        try:
            context_size(invalid)
        except PanelError as exc:
            assert exc.code == "invalid_context"
        else:
            raise AssertionError("Expected PanelError")


def test_health_and_models_online_and_demo():
    app_online = create_gateway(runtime=StubOllama(online=True))
    client = TestClient(app_online)
    resp = client.get("/api/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "connected"
    assert resp.json()["model_count"] == 2

    models = client.get("/api/models").json()["data"]
    assert any(m["id"] == "rag_lab" for m in models)
    assert any(m["id"] == CHAT_MODEL for m in models)

    app_demo = create_gateway(runtime=StubOllama(online=False))
    demo_client = TestClient(app_demo)
    assert demo_client.get("/api/health").json()["status"] == "demo"


def test_chat_completions_and_origin_guard():
    stub = StubOllama(online=True)
    client = TestClient(create_gateway(runtime=stub))

    reply = client.post(
        "/api/chat/completions",
        json={"model": CHAT_MODEL, "messages": [{"role": "user", "content": "Привет"}]},
    )
    assert reply.status_code == 200
    assert reply.json()["choices"][0]["message"]["content"] == "Привет! Локальная модель готова."
    assert len(stub.calls) == 1

    blocked = client.get("/api/health", headers={"Origin": "https://evil.example"})
    assert blocked.status_code == 403
    assert blocked.json()["error"]["code"] == "origin_denied"


def test_chat_returns_clean_503_when_ollama_offline():
    def fail_connect(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("All connection attempts failed", request=request)

    runtime = Ollama(client=httpx.AsyncClient(transport=httpx.MockTransport(fail_connect), base_url="http://127.0.0.1:11434"))
    client = TestClient(create_gateway(runtime=runtime))

    reply = client.post(
        "/api/chat/completions",
        json={"model": CHAT_MODEL, "messages": [{"role": "user", "content": "Привет"}]},
    )
    assert reply.status_code == 503
    assert reply.json()["error"]["code"] == "ollama_unavailable"


def test_chat_returns_404_when_model_missing():
    def missing_model(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": "model 'qwen3:14b' not found"}, request=request)

    runtime = Ollama(client=httpx.AsyncClient(transport=httpx.MockTransport(missing_model), base_url="http://127.0.0.1:11434"))
    client = TestClient(create_gateway(runtime=runtime))

    reply = client.post(
        "/api/chat/completions",
        json={"model": CHAT_MODEL, "messages": [{"role": "user", "content": "Привет"}]},
    )
    assert reply.status_code == 404
    assert reply.json()["error"]["code"] == "model_not_found"
