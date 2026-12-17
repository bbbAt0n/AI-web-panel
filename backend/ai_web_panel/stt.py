"""Контракт локального распознавания речи (STT) с выделенным CPU-воркером."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
from time import perf_counter
from typing import Protocol

from .audio import MAX_AUDIO_BYTES
from .errors import PanelError

BACKEND_ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "Systran/faster-whisper-small"
MODEL_REVISION = "536b0662742c02347bc0e980a01041f333bce120"
MODEL_FILES = ("model.bin", "config.json", "tokenizer.json", "vocabulary.txt")


@dataclass(frozen=True)
class SttSettings:
    model_dir: Path = field(default_factory=lambda: BACKEND_ROOT / ".models" / "faster-whisper-small")
    temp_dir: Path = field(default_factory=lambda: BACKEND_ROOT / ".local" / "tmp")
    cpu_threads: int = 4
    timeout_seconds: float = 120.0
    vad: bool = True


class TranscriptionProvider(Protocol):
    def transcribe(self, audio: bytes) -> dict: ...
    def health(self) -> dict: ...


class LocalWhisperProvider:
    """Запускает распознавание в отдельном процессе voice_worker на CPU."""

    def __init__(self, settings: SttSettings | None = None):
        self.settings = settings or SttSettings()
        self._slot = threading.Lock()

    def health(self) -> dict:
        ready = all((self.settings.model_dir / name).is_file() for name in MODEL_FILES)
        return {
            "stt": "available" if ready else "model_missing",
            "ready": ready,
            "device": "cpu",
            "compute_type": "int8",
            "model": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "cpu_threads": self.settings.cpu_threads,
            "busy": self._slot.locked(),
        }

    def transcribe(self, audio: bytes) -> dict:
        if not audio:
            raise PanelError("empty_audio", "Аудиозапись пуста.")
        if len(audio) > MAX_AUDIO_BYTES:
            raise PanelError("audio_too_large", "Размер аудио не должен превышать 20 МиБ.", 413)
        if not self.health()["ready"]:
            raise PanelError(
                "model_missing",
                "Локальные веса faster-whisper-small не найдены в .models/faster-whisper-small.",
                503,
            )
        if not self._slot.acquire(blocking=False):
            raise PanelError("voice_busy", "Распознавание уже выполняется, подождите.", 409)

        start = perf_counter()
        try:
            self.settings.temp_dir.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix="stt-", dir=self.settings.temp_dir) as directory:
                audio_path = Path(directory) / "input.media"
                audio_path.write_bytes(audio)
                command = [
                    sys.executable,
                    "-m",
                    "ai_web_panel.voice_worker",
                    "--audio",
                    str(audio_path),
                    "--model-dir",
                    str(self.settings.model_dir),
                    "--cpu-threads",
                    str(self.settings.cpu_threads),
                ]
                if not self.settings.vad:
                    command.append("--no-vad")
                env = dict(
                    os.environ,
                    HF_HUB_OFFLINE="1",
                    TRANSFORMERS_OFFLINE="1",
                    HF_HUB_DISABLE_TELEMETRY="1",
                    CUDA_VISIBLE_DEVICES="-1",
                    OMP_NUM_THREADS=str(self.settings.cpu_threads),
                    OPENBLAS_NUM_THREADS=str(self.settings.cpu_threads),
                    MKL_NUM_THREADS=str(self.settings.cpu_threads),
                    PYTHONUTF8="1",
                )
                result = subprocess.run(
                    command,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=self.settings.timeout_seconds,
                    cwd=BACKEND_ROOT,
                    env=env,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                )
                try:
                    payload = json.loads(result.stdout)
                except (ValueError, TypeError) as exc:
                    logging.getLogger(__name__).error("STT worker failure: %s", result.stderr[-4000:])
                    raise PanelError("worker_failed", "STT-воркер вернул некорректный ответ.", 503) from exc
                if "error" in payload:
                    details = payload["error"]
                    raise PanelError(details["code"], details["message"], details.get("status", 422))
                if result.returncode != 0 or not payload.get("text"):
                    raise PanelError("worker_failed", "STT-воркер не вернул распознанный текст.", 503)
                payload["request_ms"] = round((perf_counter() - start) * 1000)
                return payload
        except subprocess.TimeoutExpired as exc:
            raise PanelError("transcription_timeout", "Превышено время распознавания речи.", 504) from exc
        except OSError as exc:
            raise PanelError("local_io_failed", "Не удалось запустить STT-воркер.", 503) from exc
        finally:
            self._slot.release()
