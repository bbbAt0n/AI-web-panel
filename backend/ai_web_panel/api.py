"""FastAPI-приложение AI Web Panel (базовый маршрутизатор чата и проверки состояния)."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, File, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException

from .audio import MAX_AUDIO_BYTES
from .errors import PanelError
from .lipsync import LipsyncGenerateRequest, LipsyncService
from .ollama import CHAT_MODEL, EMBED_MODEL, Ollama
from .rag import RagService
from .speech_text import prepare_speech
from .stt import LocalWhisperProvider, TranscriptionProvider
from .tts import SpeechService
from .vision_detect import VisionRequest, VisionService

ALLOWED_AUDIO_EXTENSIONS = {".wav", ".webm", ".ogg", ".mp3", ".m4a", ".flac", ".mp4"}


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


class RagQueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=4, ge=1, le=20)


class SpeechPrepareRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=4000)
    normalize: bool = True


class SynthesisRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=2400)
    provider: str | None = None
    voice_id: str | None = None
    normalize: bool = True


def create_app(
    runtime: Ollama | None = None,
    rag_service: RagService | None = None,
    stt_provider: TranscriptionProvider | None = None,
    speech_service: SpeechService | None = None,
    vision_service: VisionService | None = None,
    lipsync_service: LipsyncService | None = None,
) -> FastAPI:
    ollama = runtime or Ollama()
    rag = rag_service or RagService(runtime=ollama)
    stt = stt_provider or LocalWhisperProvider()
    speech = speech_service or SpeechService()
    vision = vision_service or VisionService()
    lipsync = lipsync_service or LipsyncService(speech=speech)
    application = FastAPI(title="AI Web Panel", version="0.1.0")
    application.state.ollama = ollama
    application.state.rag = rag
    application.state.stt = stt
    application.state.speech = speech
    application.state.vision = vision
    application.state.lipsync = lipsync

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

    @application.post("/api/rag/query")
    async def rag_query(payload: RagQueryRequest):
        return await rag.query(payload.question, top_k=payload.top_k)

    @application.get("/api/voice/health")
    def voice_health():
        result = stt.health()
        result["tts"] = speech.capabilities()
        return result

    @application.post("/api/voice/transcribe")
    async def voice_transcribe(audio: UploadFile = File(...)):
        try:
            if Path(audio.filename or "").suffix.lower() not in ALLOWED_AUDIO_EXTENSIONS:
                raise PanelError(
                    "unsupported_format",
                    "Используйте WAV, WebM, Ogg, MP3, M4A или FLAC.",
                    415,
                )
            data = await audio.read(MAX_AUDIO_BYTES + 1)
            if not data:
                raise PanelError("empty_audio", "Аудиозапись пуста.")
            if len(data) > MAX_AUDIO_BYTES:
                raise PanelError("audio_too_large", "Размер аудио не должен превышать 20 МиБ.", 413)
            return await run_in_threadpool(stt.transcribe, data)
        finally:
            await audio.close()

    @application.post("/api/voice/prepare")
    def voice_prepare(payload: SpeechPrepareRequest):
        return prepare_speech(payload.text, normalize=payload.normalize)

    @application.post("/api/voice/synthesize")
    async def voice_synthesize(payload: SynthesisRequest):
        return await speech.synthesize(
            payload.text,
            provider=payload.provider,
            voice_id=payload.voice_id,
            normalize=payload.normalize,
        )

    @application.get("/api/voice/audio/{job_id}.wav")
    def voice_audio(job_id: str):
        return FileResponse(speech.audio_path(job_id), media_type="audio/wav")

    @application.get("/api/vision/health")
    def vision_health():
        return vision.health()

    @application.post("/api/vision/detect")
    async def vision_detect(payload: VisionRequest):
        return await vision.detect(payload)

    @application.get("/api/lipsync/health")
    def lipsync_health():
        return lipsync.health()

    @application.post("/api/lipsync/generate")
    async def lipsync_generate(payload: LipsyncGenerateRequest):
        return await lipsync.generate(payload)

    @application.get("/api/lipsync/jobs/{job_id}")
    def lipsync_job(job_id: str):
        return lipsync.get_job(job_id)

    @application.get("/api/lipsync/video/{job_id}.mp4")
    def lipsync_video(job_id: str):
        return FileResponse(lipsync.video_path(job_id), media_type="video/mp4")

    return application


app = create_app()
