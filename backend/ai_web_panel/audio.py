"""Декодирование аудио с проверкой размера, длительности и уровня сигнала."""

from __future__ import annotations

import io
import wave

import numpy as np

from .errors import PanelError

SAMPLE_RATE = 16000
MAX_AUDIO_BYTES = 20 * 1024 * 1024
MAX_SECONDS = 60.0


def _decode_pcm_wav(data: bytes, max_seconds: float) -> np.ndarray | None:
    if not (len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WAVE"):
        return None
    try:
        with wave.open(io.BytesIO(data), "rb") as wf:
            channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            rate = wf.getframerate()
            frames = wf.getnframes()
            if channels < 1 or channels > 8 or rate < 1000 or rate > 192000:
                raise PanelError(
                    "invalid_audio",
                    "Audio must have 1-8 channels and sample rate <= 192 kHz.",
                )
            duration = frames / float(rate)
            if duration > max_seconds + 0.1:
                raise PanelError(
                    "audio_too_long",
                    f"Audio duration must not exceed {max_seconds:g} seconds.",
                )
            if sample_width not in (1, 2, 4):
                return None
            raw = wf.readframes(frames)
    except PanelError:
        raise
    except (wave.Error, EOFError) as exc:
        raise PanelError("invalid_audio", "Invalid WAV audio container.") from exc

    if sample_width == 1:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sample_width == 2:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    else:
        arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0

    if channels > 1:
        arr = arr.reshape(-1, channels).mean(axis=1)

    if rate != SAMPLE_RATE and len(arr) > 0:
        target_len = max(1, round(len(arr) * SAMPLE_RATE / rate))
        x_old = np.linspace(0.0, 1.0, num=len(arr), endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
        arr = np.interp(x_new, x_old, arr).astype(np.float32)
    return arr.astype(np.float32)


def prepare_audio(
    data: bytes,
    *,
    max_bytes: int = MAX_AUDIO_BYTES,
    max_seconds: float = MAX_SECONDS,
) -> np.ndarray:
    """Декодирует аудио в моно 16 кГц float32 и проверяет ограничения."""
    if not data:
        raise PanelError("empty_audio", "Аудиозапись пуста.")
    if len(data) > max_bytes:
        raise PanelError("audio_too_large", "Размер аудио не должен превышать 20 МиБ.", 413)

    audio = _decode_pcm_wav(data, max_seconds)
    if audio is None:
        try:
            import av
        except ImportError as exc:
            raise PanelError(
                "invalid_audio",
                "Для декодирования сжатых форматов установите пакет av или используйте PCM WAV.",
            ) from exc

        parts = []
        count = 0
        limit = int(max_seconds * SAMPLE_RATE)
        try:
            with av.open(io.BytesIO(data), mode="r") as container:
                if not container.streams.audio:
                    raise PanelError("invalid_audio", "В файле отсутствует аудиодорожка.")
                stream = container.streams.audio[0]
                context = stream.codec_context
                if context.sample_rate > 192000 or len(context.layout.channels) > 8:
                    raise PanelError(
                        "invalid_audio",
                        "Audio must have at most 8 channels and sample rate <= 192 kHz.",
                    )
                if stream.duration is not None and float(stream.duration * stream.time_base) > max_seconds + 0.1:
                    raise PanelError(
                        "audio_too_long",
                        f"Audio duration must not exceed {max_seconds:g} seconds.",
                    )
                resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)

                def collect(frame):
                    nonlocal count
                    for converted in resampler.resample(frame):
                        array = converted.to_ndarray().reshape(-1)
                        count += len(array)
                        if count > limit:
                            raise PanelError(
                                "audio_too_long",
                                f"Audio duration must not exceed {max_seconds:g} seconds.",
                            )
                        parts.append(array)

                for frame in container.decode(stream):
                    collect(frame)
                collect(None)
        except PanelError:
            raise
        except Exception as exc:
            raise PanelError(
                "invalid_audio",
                "Не удалось декодировать аудиофайл (поддерживаются WAV, WebM, Ogg, MP3, M4A, FLAC).",
            ) from exc
        if count == 0:
            raise PanelError("audio_too_short", "Запишите минимум 0.1 секунды речи.")
        audio = np.concatenate(parts).astype(np.float32) / 32768.0

    if len(audio) < int(0.1 * SAMPLE_RATE):
        raise PanelError("audio_too_short", "Запишите минимум 0.1 секунды речи.")
    if not np.isfinite(audio).all():
        raise PanelError("invalid_audio", "Аудиозапись содержит некорректные отсчёты.")
    if float(np.sqrt(np.mean(audio ** 2))) < 0.00001:
        raise PanelError("silent_audio", "В записи обнаружена тишина. Проверьте микрофон.")
    return audio
