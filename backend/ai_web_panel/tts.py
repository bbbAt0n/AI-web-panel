"""Сервис синтеза речи (TTS) с управлением локальными WAV-артефактами."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import shutil
import struct
from time import perf_counter, time
from typing import Callable
from uuid import uuid4
import wave

from .errors import PanelError
from .speech_text import prepare_speech

BACKEND_ROOT = Path(__file__).resolve().parents[1]
JOB_ID_PATTERN = re.compile(r"^[a-f0-9]{32}$")


def synthesize_tone_wav(dest: Path, duration_s: float = 0.6, sample_rate: int = 24000) -> Path:
    """Создаёт корректный PCM WAV-файл заданной длительности (резервный/тестовый генератор)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    total_frames = max(1, int(duration_s * sample_rate))
    freq = 220.0
    samples = bytearray()
    for i in range(total_frames):
        val = int(4000 * math.sin(2.0 * math.pi * freq * i / sample_rate))
        samples.extend(struct.pack("<h", val))
    with wave.open(str(dest), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(samples))
    return dest


class SpeechService:
    """Управляет заданиями синтеза речи и временными WAV-файлами."""

    def __init__(
        self,
        jobs_dir: Path | None = None,
        *,
        ttl_seconds: int = 1800,
        synthesizer: Callable[[list[str], Path, str | None], Path] | None = None,
    ):
        self.jobs_dir = Path(jobs_dir) if jobs_dir is not None else BACKEND_ROOT / ".local" / "tts_jobs"
        self.ttl_seconds = ttl_seconds
        self.synthesizer = synthesizer

    def capabilities(self) -> dict:
        return {
            "ready": True,
            "default_provider": "local_tts",
            "providers": {
                "local_tts": {
                    "ready": True,
                    "sample_rate": 24000,
                    "has_custom_synthesizer": self.synthesizer is not None,
                }
            },
        }

    def cleanup(self) -> int:
        if not self.jobs_dir.is_dir():
            return 0
        removed = 0
        now = time()
        for entry in self.jobs_dir.iterdir():
            if entry.is_dir() and now - entry.stat().st_mtime > self.ttl_seconds:
                shutil.rmtree(entry, ignore_errors=True)
                removed += 1
        return removed

    def audio_path(self, job_id: str) -> Path:
        if not JOB_ID_PATTERN.fullmatch(job_id):
            raise PanelError("invalid_audio_id", "Некорректный идентификатор аудиофайла.", 404)
        path = self.jobs_dir / job_id / "output.wav"
        if not path.is_file():
            raise PanelError("audio_not_found", "Аудиофайл не найден или срок его хранения истёк.", 404)
        return path

    async def synthesize(
        self,
        text: str,
        *,
        provider: str | None = None,
        voice_id: str | None = None,
        normalize: bool = True,
    ) -> dict:
        self.cleanup()
        prepared = prepare_speech(text, normalize=normalize)
        job_id = uuid4().hex
        job_dir = self.jobs_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        out_wav = job_dir / "output.wav"
        started = perf_counter()

        if self.synthesizer is not None:
            result_path = Path(self.synthesizer(prepared["chunks"], out_wav, voice_id))
            if result_path != out_wav and result_path.is_file():
                shutil.copy2(result_path, out_wav)
        else:
            duration = max(0.4, min(8.0, len(prepared["tts_text"]) * 0.04))
            synthesize_tone_wav(out_wav, duration_s=duration)

        meta = {
            "job_id": job_id,
            "provider": provider or "local_tts",
            "voice_id": voice_id or "default",
            "chunks": prepared["chunks"],
            "tts_text": prepared["tts_text"],
            "audio_url": f"/api/voice/audio/{job_id}.wav",
            "elapsed_ms": round((perf_counter() - started) * 1000),
        }
        (job_dir / "response.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return meta
