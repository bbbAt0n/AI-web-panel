"""Тесты для Лабораторной работы 4: детекция объектов на фото (YOLO) и отрисовка рамок."""

import base64
import io

from fastapi.testclient import TestClient
from PIL import Image

from ai_web_panel.annotation_render import draw_boxes, filled, outlines
from ai_web_panel.gateway import create_gateway
from ai_web_panel.vision_detect import VisionRequest, VisionService, simple_plan
from ai_web_panel.vision_worker import decode_image


def _sample_jpeg_b64(width: int = 320, height: int = 240) -> str:
    img = Image.new("RGB", (width, height), color=(180, 195, 210))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


def test_simple_plan_ru_and_en():
    ru_plan = simple_plan("Найди машины, грузовики и людей на фото")
    assert set(ru_plan.categories) == {"car", "truck", "person"}
    assert ru_plan.task == "detect"
    assert ru_plan.language == "ru"

    count_plan = simple_plan("Count cars and buses in this photo")
    assert set(count_plan.categories) == {"car", "bus"}
    assert count_plan.task == "count"
    assert count_plan.language == "en"


def test_annotation_render_boxes_and_contours():
    img = Image.new("RGB", (320, 240), color=(240, 240, 240))
    detections = [
        {"id": 0, "category": "car", "confidence": 0.91, "box": [20.0, 40.0, 140.0, 160.0]},
        {"id": 1, "category": "person", "confidence": 0.87, "box": [180.0, 30.0, 230.0, 190.0]},
    ]
    boxed = draw_boxes(img, detections, language="ru")
    assert boxed.size == (320, 240)

    polygons = [
        [[20, 40], [140, 40], [140, 160], [20, 160]],
        [[180, 30], [230, 30], [230, 190], [180, 190]],
    ]
    outlined = outlines(img, polygons, expected=2)
    shaded = filled(img, polygons, expected=2, color="#10b981")
    assert outlined.size == (320, 240)
    assert shaded.size == (320, 240)


def test_vision_endpoint_detects_cars_and_people():
    def mock_detector(image, plan):
        assert image.size == (320, 240)
        assert "car" in plan["categories"]
        return [
            {"id": 0, "category": "car", "confidence": 0.94, "box": [15.0, 50.0, 150.0, 170.0]},
            {"id": 1, "category": "person", "confidence": 0.88, "box": [180.0, 35.0, 220.0, 180.0]},
        ]

    service = VisionService(detector=mock_detector)
    client = TestClient(create_gateway(vision_service=service))

    assert client.get("/api/vision/health").json()["ready"] is True

    img_b64 = _sample_jpeg_b64()
    resp = client.post(
        "/api/vision/detect",
        json={"image": img_b64, "text": "Посчитай машины и людей на фотографии"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["counts"]["car"] == 1
    assert data["counts"]["person"] == 1
    assert len(data["detections"]) == 2
    assert "автомобили: 1" in data["summary"]
    annotated = decode_image(data["boxes_image"])
    assert annotated.size == (320, 240)


def test_vision_request_rejects_non_image():
    bad = base64.b64encode(b"not an image").decode()
    try:
        VisionRequest(image=bad, text="cars")
    except Exception:
        pass
    else:
        raise AssertionError("Expected validation error for non-image payload")
