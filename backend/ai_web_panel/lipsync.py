"""Сервис генерации говорящего видео с синхронизацией губ (Lab 5 — Lipsync)."""

from __future__ import annotations

import asyncio
import base64
from collections import OrderedDict
from copy import deepcopy
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import stat
from time import perf_counter
from typing import Callable, Literal
from uuid import uuid4
import wave

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .errors import PanelError
from .tts import SpeechService
from .video_workflows import (
    DEFAULT_PROMPT,
    INFINITETALK_FPS,
    LIPSYNC_MODEL_LABEL,
    LIPSYNC_PRESETS,
    REQUIRED_MODEL_FILES,
    build_lipsync_workflow,
    infinitetalk_num_frames,
    target_frame_count,
)

BACKEND_ROOT = Path(__file__).resolve().parents[1]
JOB_ID_PATTERN = re.compile(r"^[a-f0-9]{32}$")
MAX_IMAGE_UPLOAD_BYTES = 6 * 1024**2
MAX_AUDIO_SECONDS = 90.0


def _image_magic_ok(data: bytes) -> bool:
    return (
        data.startswith(b"\x89PNG\r\n\x1a\n")
        or data.startswith(b"\xff\xd8\xff")
        or (len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP")
    )


def _decode_base64_payload(raw: str, max_bytes: int, code: str, message: str) -> bytes:
    payload = raw.strip()
    if payload.startswith("data:") and "," in payload:
        payload = payload.split(",", 1)[1]
    try:
        decoded = base64.b64decode(payload, validate=True)
    except (ValueError, TypeError) as exc:
        raise PanelError(code, message, 422) from exc
    if not decoded or len(decoded) > max_bytes:
        raise PanelError(code, message, 413 if len(decoded) > max_bytes else 422)
    return decoded


class LipsyncGenerateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str | None = Field(default=None, min_length=1, max_length=2400)
    audio_job_id: str | None = None
    portrait: str = "default_portrait"
    image_base64: str | None = None
    preset: Literal["best", "quality", "draft"] = "draft"
    prompt: str = Field(default=DEFAULT_PROMPT, min_length=1, max_length=500)
    seed: int | None = Field(default=None, ge=0, le=2**31 - 1, strict=True)
    normalize: bool = True

    @field_validator("audio_job_id")
    @classmethod
    def check_audio_job_id(cls, value: str | None) -> str | None:
        if value is not None and not JOB_ID_PATTERN.fullmatch(value):
            raise ValueError("Invalid audio_job_id.")
        return value

    @field_validator("text", "prompt")
    @classmethod
    def clean_non_empty(cls, value: str | None) -> str | None:
        if value is not None:
            stripped = value.strip()
            if not stripped:
                raise ValueError("Field cannot be blank.")
            return stripped
        return value

    @model_validator(mode="after")
    def check_source(self):
        if not self.text and not self.audio_job_id:
            raise ValueError("Provide text or audio_job_id.")
        return self


class LipsyncStore:
    """Хранилище истории заданий генерации lipsync-видео."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "history.json"
        if self.path.exists():
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
            if self.data.get("version") != 1:
                raise ValueError("Unsupported lipsync history version")
        else:
            self.data = {"version": 1, "jobs": {}}
        self.data.setdefault("jobs", {})

    def flush(self) -> None:
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)

    def save_job(self, job: dict) -> None:
        self.data["jobs"][job["job_id"]] = deepcopy(job)
        self.flush()


class LipsyncService:
    """Управляет подготовкой аудио/портрета, сборкой workflow и рендерингом видео."""

    def __init__(
        self,
        speech: SpeechService | None = None,
        *,
        models_dir: Path | None = None,
        output_dir: Path | None = None,
        renderer: Callable[[dict, Path, Path, Path], Path] | None = None,
    ):
        self.speech = speech or SpeechService()
        self.models_dir = Path(models_dir) if models_dir is not None else BACKEND_ROOT / ".models" / "lipsync"
        self.output = Path(output_dir) if output_dir is not None else BACKEND_ROOT / ".local" / "lipsync"
        self.videos_dir = self.output / "videos"
        self.staging_dir = self.output / "staging"
        self.videos_dir.mkdir(parents=True, exist_ok=True)
        self.staging_dir.mkdir(parents=True, exist_ok=True)
        self.store = LipsyncStore(self.output)
        self.jobs: OrderedDict[str, dict] = OrderedDict(self.store.data.get("jobs", {}))
        self.renderer = renderer

    def missing_model_files(self) -> list[str]:
        missing: list[str] = []
        for folder, name, min_bytes in REQUIRED_MODEL_FILES:
            candidate = self.models_dir / folder / name
            try:
                info = candidate.stat()
                ok = stat.S_ISREG(info.st_mode) and info.st_size >= min_bytes
            except OSError:
                ok = False
            if not ok:
                missing.append(f"{folder}/{name}")
        return missing

    def health(self) -> dict:
        ffmpeg_ok = bool(shutil.which("ffmpeg")) and bool(shutil.which("ffprobe"))
        missing = self.missing_model_files()
        return {
            "model": LIPSYNC_MODEL_LABEL,
            "ffmpeg": ffmpeg_ok,
            "speech_ready": self.speech.capabilities().get("ready", False),
            "ready": self.renderer is not None or (ffmpeg_ok and not missing),
            "missing_models": missing,
            "fps": INFINITETALK_FPS,
            "presets": {
                key: {
                    "label": val["label"],
                    "width": val["width"],
                    "height": val["height"],
                    "steps": val["steps"],
                }
                for key, val in LIPSYNC_PRESETS.items()
            },
        }

    @staticmethod
    def audio_duration_wav(path: Path) -> float:
        with wave.open(str(path), "rb") as wf:
            rate = wf.getframerate()
            if rate <= 0:
                raise PanelError("invalid_audio", "Некорректная частота дискретизации WAV.", 422)
            return wf.getnframes() / float(rate)

    def video_path(self, job_id: str) -> Path:
        if not JOB_ID_PATTERN.fullmatch(job_id):
            raise PanelError("invalid_video_id", "Некорректный идентификатор видео.", 404)
        path = self.videos_dir / f"{job_id}.mp4"
        if not path.is_file():
            raise PanelError("video_not_found", "Видеофайл не найден.", 404)
        return path

    def get_job(self, job_id: str) -> dict:
        if not JOB_ID_PATTERN.fullmatch(job_id) or job_id not in self.jobs:
            raise PanelError("job_not_found", "Задание lipsync не найдено.", 404)
        return self.jobs[job_id]

    async def generate(self, payload: LipsyncGenerateRequest) -> dict:
        started = perf_counter()
        job_id = uuid4().hex
        seed = payload.seed if payload.seed is not None else secrets.randbelow(2**31 - 1)
        work_dir = self.staging_dir / job_id
        work_dir.mkdir(parents=True, exist_ok=True)

        if payload.image_base64:
            decoded = _decode_base64_payload(
                payload.image_base64,
                MAX_IMAGE_UPLOAD_BYTES,
                "invalid_portrait",
                "Портрет должен быть в формате PNG, JPG или WebP до 6 МиБ.",
            )
            if not _image_magic_ok(decoded):
                raise PanelError("invalid_portrait", "Поддерживаются только PNG, JPG и WebP.", 422)
            portrait_path = work_dir / "portrait.img"
            portrait_path.write_bytes(decoded)
        else:
            portrait_path = work_dir / f"{payload.portrait}.png"
            portrait_path.write_bytes(b"PORTRAIT_STUB")

        if payload.audio_job_id:
            audio_wav = self.speech.audio_path(payload.audio_job_id)
            audio_job_id = payload.audio_job_id
        else:
            synth = await self.speech.synthesize(
                payload.text or "",
                normalize=payload.normalize,
            )
            audio_job_id = synth["job_id"]
            audio_wav = self.speech.audio_path(audio_job_id)

        duration_s = await asyncio.to_thread(self.audio_duration_wav, audio_wav)
        if duration_s < 0.1 or duration_s > MAX_AUDIO_SECONDS:
            raise PanelError(
                "audio_duration_invalid",
                f"Длительность аудио должна быть от 0.1 до {int(MAX_AUDIO_SECONDS)} с.",
                422,
            )

        frames = infinitetalk_num_frames(duration_s, INFINITETALK_FPS)
        trimmed_frames = target_frame_count(duration_s, INFINITETALK_FPS)
        workflow = build_lipsync_workflow(
            image_relpath=portrait_path.name,
            audio_relpath=audio_wav.name,
            filename_prefix=f"lipsync_{job_id}",
            num_frames=frames,
            seed=seed,
            preset_name=payload.preset,
            positive_prompt=payload.prompt,
        )

        out_mp4 = self.videos_dir / f"{job_id}.mp4"
        if self.renderer is not None:
            rendered = await asyncio.to_thread(
                self.renderer, workflow, portrait_path, audio_wav, out_mp4
            )
            if Path(rendered) != out_mp4 and Path(rendered).is_file():
                shutil.copy2(rendered, out_mp4)
            state = "done"
            video_url = f"/api/lipsync/video/{job_id}.mp4"
        else:
            missing = self.missing_model_files()
            if missing:
                raise PanelError(
                    "lipsync_model_missing",
                    "Веса Wan2.1 InfiniteTalk не найдены в .models/lipsync.",
                    503,
                )
            raise PanelError(
                "lipsync_renderer_unavailable",
                "Внешний видеорендерер не подключён.",
                503,
            )

        job = {
            "job_id": job_id,
            "state": state,
            "preset": payload.preset,
            "seed": seed,
            "audio_job_id": audio_job_id,
            "duration_s": round(duration_s, 3),
            "frames": trimmed_frames,
            "window_frames": frames,
            "fps": INFINITETALK_FPS,
            "video_url": video_url,
            "workflow_nodes": len(workflow),
            "elapsed_ms": round((perf_counter() - started) * 1000),
        }
        self.jobs[job_id] = job
        self.store.save_job(job)
        return job
