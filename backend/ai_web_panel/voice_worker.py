"""Изолированный офлайн-воркер распознавания речи на базе faster-whisper (CPU)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import psutil

from .audio import prepare_audio
from .errors import PanelError
from .stt import MODEL_ID, MODEL_REVISION


def transcribe_file(audio_path: Path, model_dir: Path, cpu_threads: int, vad: bool) -> dict:
    from faster_whisper import WhisperModel

    start = perf_counter()
    audio = prepare_audio(audio_path.read_bytes())
    decoded = perf_counter()
    model = WhisperModel(
        str(model_dir),
        device="cpu",
        compute_type="int8",
        cpu_threads=cpu_threads,
        num_workers=1,
        local_files_only=True,
    )
    loaded = perf_counter()
    segments, info = model.transcribe(
        audio,
        language="ru",
        task="transcribe",
        beam_size=5,
        temperature=0,
        condition_on_previous_text=False,
        vad_filter=vad,
        vad_parameters={"min_silence_duration_ms": 500} if vad else None,
    )
    duration_ms = round(len(audio) / 16)
    content = [
        {
            "start_ms": max(0, min(round(s.start * 1000), duration_ms)),
            "end_ms": max(0, min(round(s.end * 1000), duration_ms)),
            "text": s.text.strip(),
        }
        for s in segments
    ]
    text = " ".join(s["text"] for s in content).strip()
    if not text:
        raise PanelError("no_speech", "Русская речь не распознана.")
    end = perf_counter()
    memory = psutil.Process().memory_info()
    return {
        "text": text,
        "language": info.language,
        "duration_ms": duration_ms,
        "segments": content,
        "device": "cpu",
        "compute_type": "int8",
        "cpu_threads": cpu_threads,
        "vad": vad,
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "decode_ms": round((decoded - start) * 1000),
        "load_ms": round((loaded - decoded) * 1000),
        "inference_ms": round((end - loaded) * 1000),
        "processing_ms": round((end - start) * 1000),
        "worker_rss_bytes": memory.rss,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", required=True, type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--cpu-threads", type=int, default=4, choices=range(1, 9))
    parser.add_argument("--no-vad", action="store_true")
    args = parser.parse_args()
    try:
        result = transcribe_file(args.audio, args.model_dir, args.cpu_threads, not args.no_vad)
    except PanelError as error:
        result = error.payload()
        result["error"]["status"] = error.status
    except Exception:
        import traceback

        traceback.print_exc(file=sys.stderr)
        result = {
            "error": {
                "code": "inference_failed",
                "message": "Ошибка локального STT-воркера.",
                "status": 503,
            }
        }
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return 1 if "error" in result else 0


if __name__ == "__main__":
    sys.exit(main())
