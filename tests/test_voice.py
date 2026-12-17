"""Тесты для Лабораторной работы 3: аудио-валидация, STT, нормализация текста и TTS."""

import io
import math
import struct
import wave

from fastapi.testclient import TestClient

from ai_web_panel.audio import prepare_audio
from ai_web_panel.errors import PanelError
from ai_web_panel.gateway import create_gateway
from ai_web_panel.speech_text import normalize_for_tts, prepare_speech
from ai_web_panel.stt import LocalWhisperProvider, SttSettings
from ai_web_panel.tts import SpeechService


def _make_wav_bytes(duration_s: float = 0.25, rate: int = 16000, amplitude: int = 3000) -> bytes:
    buf = io.BytesIO()
    n_frames = int(duration_s * rate)
    frames = bytearray()
    for i in range(n_frames):
        val = int(amplitude * math.sin(2 * math.pi * 440 * i / rate))
        frames.extend(struct.pack("<h", val))
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(bytes(frames))
    return buf.getvalue()


class StubSttProvider:
    def health(self):
        return {"stt": "available", "ready": True, "device": "cpu", "compute_type": "int8"}

    def transcribe(self, audio: bytes):
        decoded = prepare_audio(audio)
        return {"text": "Тестовая расшифровка речи", "language": "ru", "samples": len(decoded)}


def test_prepare_audio_valid_and_silent():
    wav_ok = _make_wav_bytes(0.3, amplitude=4000)
    samples = prepare_audio(wav_ok)
    assert len(samples) == 4800

    wav_silent = _make_wav_bytes(0.3, amplitude=0)
    try:
        prepare_audio(wav_silent)
    except PanelError as exc:
        assert exc.code == "silent_audio"
    else:
        raise AssertionError("Expected silent_audio")


def test_russian_normalization_and_speech_chunks():
    text = (
        "<think>скрытые рассуждения</think>"
        "**RTX 4070** с 12 GB через API.\n\n"
        "Источники:\n1. doc.txt, chunk=0, distance=0.12"
    )
    prepared = prepare_speech(text, normalize=True)
    assert "скрытые рассуждения" not in prepared["tts_text"]
    assert "Источники" not in prepared["tts_text"]
    assert "двенадцатью гигабайтами" in prepared["tts_text"]
    assert "эй пи ай" in prepared["tts_text"]
    assert len(prepared["chunks"]) >= 1

    norm = normalize_for_tts("Код `API` остаётся, а внешний API заменяется.")
    assert "`API`" in norm["tts_text"]
    assert "эй пи ай" in norm["tts_text"]


def test_voice_endpoints_transcribe_and_synthesize(tmp_path):
    speech = SpeechService(jobs_dir=tmp_path / "tts_jobs")
    client = TestClient(
        create_gateway(stt_provider=StubSttProvider(), speech_service=speech)
    )

    health = client.get("/api/voice/health").json()
    assert health["ready"] is True
    assert health["tts"]["ready"] is True

    wav = _make_wav_bytes(0.3)
    tr = client.post(
        "/api/voice/transcribe",
        files={"audio": ("sample.wav", wav, "audio/wav")},
    )
    assert tr.status_code == 200
    assert tr.json()["text"] == "Тестовая расшифровка речи"

    bad_ext = client.post(
        "/api/voice/transcribe",
        files={"audio": ("sample.exe", wav, "application/octet-stream")},
    )
    assert bad_ext.status_code == 415

    synth = client.post("/api/voice/synthesize", json={"text": "Проверка синтеза речи через API"})
    assert synth.status_code == 200
    audio_url = synth.json()["audio_url"]
    audio_file = client.get(audio_url)
    assert audio_file.status_code == 200
    assert audio_file.content[:4] == b"RIFF"


def test_local_whisper_missing_model(tmp_path):
    provider = LocalWhisperProvider(SttSettings(model_dir=tmp_path / "missing"))
    assert provider.health()["ready"] is False
