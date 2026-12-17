"""Единый FastAPI-шлюз для локальной LLM (Ollama) и модулей панели."""

from __future__ import annotations

import asyncio
import json

import httpx
from fastapi import Request
from fastapi.responses import JSONResponse, StreamingResponse

from .api import create_app
from .errors import PanelError
from .ollama import Ollama, context_size

GPU_PATHS = {
    "api/chat",
    "api/generate",
    "api/embed",
    "api/embeddings",
    "v1/chat/completions",
    "v1/completions",
    "v1/embeddings",
}
READ_PATHS = {
    "": {"GET", "HEAD"},
    "api/version": {"GET"},
    "api/tags": {"GET"},
    "api/ps": {"GET"},
    "api/show": {"POST"},
    "v1/models": {"GET"},
}
HOP_HEADERS = {
    "host",
    "connection",
    "keep-alive",
    "transfer-encoding",
    "te",
    "trailer",
    "upgrade",
    "content-length",
}
ALLOWED_ORIGINS = {
    "http://127.0.0.1:5173",
    "http://localhost:5173",
    "http://127.0.0.1:3000",
    "http://localhost:3000",
    "http://127.0.0.1:11435",
    "http://localhost:11435",
}


class LocalOrigins:
    """ASGI-прослойка, разрешающая запросы только с локальных адресов."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            origin = dict(scope["headers"]).get(b"origin", b"").decode(errors="replace")
            if origin and origin not in ALLOWED_ORIGINS:
                resp = JSONResponse(
                    {"error": {"code": "origin_denied", "message": "Only local origins allowed."}},
                    status_code=403,
                )
                return await resp(scope, receive, send)
        return await self.app(scope, receive, send)


async def until_disconnect(request: Request, awaitable):
    """Отменяет тяжёлый запрос при обрыве соединения клиентом."""
    task = asyncio.create_task(awaitable)

    async def disconnected():
        while True:
            message = await request.receive()
            if message["type"] == "http.disconnect":
                return

    watcher = asyncio.create_task(disconnected())
    try:
        done, _ = await asyncio.wait({task, watcher}, return_when=asyncio.FIRST_COMPLETED)
        if task not in done:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            raise PanelError("cancelled", "Client disconnected before completion.", 499)
        return await task
    except BaseException:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        raise
    finally:
        watcher.cancel()
        await asyncio.gather(watcher, return_exceptions=True)


def create_gateway(
    runtime: Ollama | None = None,
    rag_service=None,
    stt_provider=None,
    speech_service=None,
    vision_service=None,
    lipsync_service=None,
):
    runtime = runtime or Ollama()
    app = create_app(
        runtime=runtime,
        rag_service=rag_service,
        stt_provider=stt_provider,
        speech_service=speech_service,
        vision_service=vision_service,
        lipsync_service=lipsync_service,
    )
    app.title = "AI Web Panel Gateway"
    app.add_middleware(LocalOrigins)
    gpu_lock = asyncio.Lock()

    @app.api_route("/{path:path}", methods=["GET", "POST", "HEAD"])
    async def proxy_ollama(path: str, request: Request):
        clean = path.strip("/")
        is_gpu = clean in GPU_PATHS
        is_read = clean in READ_PATHS and request.method in READ_PATHS[clean]
        if not is_gpu and not is_read:
            raise PanelError("unsupported_route", f"Route /{clean} is not exposed by gateway.", 404)

        data = await request.body()
        if is_gpu and data:
            try:
                payload = json.loads(data)
            except ValueError as exc:
                raise PanelError("invalid_json", "Request body must be valid JSON.", 400) from exc
            options = payload.get("options") if isinstance(payload, dict) else None
            if isinstance(options, dict) and "num_ctx" in options:
                context_size(options["num_ctx"])

        headers = {
            key: value
            for key, value in request.headers.items()
            if key.lower() not in HOP_HEADERS
        }
        headers["accept-encoding"] = "identity"
        upstream_req = runtime.client.build_request(
            request.method,
            "/" + clean,
            params=request.query_params,
            content=data,
            headers=headers,
        )

        async def send_upstream():
            return await until_disconnect(
                request, runtime.client.send(upstream_req, stream=True)
            )

        try:
            if is_gpu:
                async with gpu_lock:
                    upstream = await send_upstream()
            else:
                upstream = await send_upstream()
        except httpx.HTTPError as exc:
            raise PanelError("ollama_unavailable", "Local Ollama server is unavailable.", 503) from exc

        resp_headers = {
            key: value
            for key, value in upstream.headers.items()
            if key.lower() not in HOP_HEADERS
        }

        async def stream_body():
            try:
                async for chunk in upstream.aiter_raw():
                    yield chunk
            finally:
                await upstream.aclose()

        return StreamingResponse(
            stream_body(),
            status_code=upstream.status_code,
            headers=resp_headers,
        )

    return app


app = create_gateway()
