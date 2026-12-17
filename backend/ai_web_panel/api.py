"""FastAPI-приложение AI Web Panel (базовый маршрутизатор чата и проверки состояния)."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.exceptions import HTTPException

from .errors import PanelError
from .ollama import CHAT_MODEL, EMBED_MODEL, Ollama


class ChatMessageIn(BaseModel):
    model_config = ConfigDict(extra="ignore")
    role: str = Field(pattern="^(system|user|assistant)$")
    content: str = Field(min_length=1, max_length=32000)


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    model: str = CHAT_MODEL
    messages: list[ChatMessageIn] = Field(min_length=1, max_length=64)
    temperature: float = Field(default=0.6, ge=0.0, le=2.0)
    num_ctx: int | None = None
    think: bool = False


def create_app(runtime: Ollama | None = None) -> FastAPI:
    ollama = runtime or Ollama()
    application = FastAPI(title="AI Web Panel", version="0.1.0")
    application.state.ollama = ollama

    @application.exception_handler(PanelError)
    async def panel_error(_request, error: PanelError):
        return JSONResponse(error.payload(), status_code=error.status)

    @application.exception_handler(RequestValidationError)
    async def validation_error(_request, _error):
        return JSONResponse(
            {"error": {"code": "invalid_request", "message": "Некорректные параметры запроса."}},
            status_code=422,
        )

    @application.exception_handler(HTTPException)
    async def http_error(_request, error: HTTPException):
        return JSONResponse(
            {"error": {"code": "http_error", "message": str(error.detail)}},
            status_code=error.status_code,
        )

    @application.get("/api/health")
    async def health():
        ollama_ok = False
        model_count = 0
        try:
            tags = await ollama.tags()
            ollama_ok = True
            model_count = len(tags)
        except Exception:
            pass
        return {
            "status": "connected" if ollama_ok else "demo",
            "ollama": ollama_ok,
            "model_count": model_count,
            "default_model": CHAT_MODEL,
            "embedding_model": EMBED_MODEL,
        }

    @application.get("/api/models")
    async def list_models():
        try:
            tags = await ollama.tags()
            items = [
                {"id": m.get("name", m.get("model", "")), "name": m.get("name", m.get("model", ""))}
                for m in tags
                if m.get("name") or m.get("model")
            ]
        except Exception:
            items = [{"id": CHAT_MODEL, "name": f"{CHAT_MODEL} (локальная)"}]
        return {"data": [{"id": "rag_lab", "name": "RAG Lab (Контекст)"}, *items]}

    @application.post("/api/chat/completions")
    async def chat_completions(payload: ChatCompletionRequest):
        raw_messages = [{"role": m.role, "content": m.content} for m in payload.messages]
        result = await ollama.chat(
            raw_messages,
            model=payload.model,
            temperature=payload.temperature,
            num_ctx=payload.num_ctx,
            think=payload.think,
        )
        content = result.get("message", {}).get("content", "")
        return {
            "model": result.get("model", payload.model),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}}],
        }

    return application


app = create_app()
