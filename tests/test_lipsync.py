"""Тесты для Лабораторной работы 5: workflow lipsync-видео и сервис генерации."""

import base64
import io

from fastapi.testclient import TestClient
from PIL import Image

from ai_web_panel.gateway import create_gateway
from ai_web_panel.lipsync import LipsyncGenerateRequest, LipsyncService
from ai_web_panel.tts import SpeechService
from ai_web_panel.video_workflows import (
    INFINITETALK_FPS,
    build_lipsync_workflow,
    infinitetalk_num_frames,
    resolve_dimensions,
    target_frame_count,
)


def _portrait_png_b64() -> str:
    img = Image.new("RGB", (64, 64), color=(120, 140, 160))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def test_workflow_frame_math_and_graph():
    assert target_frame_count(1.0, INFINITETALK_FPS) == 25
    assert infinitetalk_num_frames(1.0, INFINITETALK_FPS) == 81
    assert infinitetalk_num_frames(4.0, INFINITETALK_FPS) == 153
    assert resolve_dimensions("draft", 800, 600) == (544, 416)
    assert resolve_dimensions("draft", 600, 800) == (416, 544)

    graph = build_lipsync_workflow(
        image_relpath="portrait.png",
        audio_relpath="speech.wav",
        filename_prefix="lipsync_test",
        num_frames=81,
        preset_name="draft",
    )
    assert graph["6"]["inputs"]["num_frames"] == 81
    assert graph["15"]["inputs"]["steps"] == 2
    assert graph["17"]["inputs"]["filename_prefix"] == "lipsync_test"


def test_lipsync_generate_and_fetch_video(tmp_path):
    speech = SpeechService(jobs_dir=tmp_path / "tts")

    def stub_renderer(workflow, portrait_path, audio_wav, out_mp4):
        assert portrait_path.is_file()
        assert audio_wav.is_file()
        assert "17" in workflow
        out_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom")
        return out_mp4

    service = LipsyncService(
        speech=speech,
        models_dir=tmp_path / "models",
        output_dir=tmp_path / "lipsync",
        renderer=stub_renderer,
    )
    client = TestClient(create_gateway(speech_service=speech, lipsync_service=service))

    health = client.get("/api/lipsync/health").json()
    assert health["ready"] is True
    assert health["fps"] == 25

    resp = client.post(
        "/api/lipsync/generate",
        json={
            "text": "Привет! Это тестовая озвучка для синхронизации губ.",
            "image_base64": _portrait_png_b64(),
            "preset": "draft",
            "seed": 42,
        },
    )
    assert resp.status_code == 200
    job = resp.json()
    assert job["state"] == "done"
    assert job["seed"] == 42
    assert job["workflow_nodes"] == 17

    fetched = client.get(f"/api/lipsync/jobs/{job['job_id']}")
    assert fetched.status_code == 200
    assert fetched.json()["job_id"] == job["job_id"]

    video = client.get(job["video_url"])
    assert video.status_code == 200
    assert b"ftypmp42" in video.content


def test_lipsync_request_requires_text_or_audio():
    try:
        LipsyncGenerateRequest(portrait="default_portrait")
    except Exception:
        pass
    else:
        raise AssertionError("Expected validation error when both text and audio_job_id are missing")
