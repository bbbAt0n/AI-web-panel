"""Локальный воркер детекции объектов на фото с помощью YOLO."""

from __future__ import annotations

import base64
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
from time import perf_counter
import warnings

os.environ.setdefault("YOLO_AUTOINSTALL", "false")
os.environ.setdefault("YOLO_OFFLINE", "true")

from PIL import Image, ImageOps, UnidentifiedImageError

from .annotation_render import draw_boxes, filled, labels, outlines

Image.MAX_IMAGE_PIXELS = 16_777_216
warnings.simplefilter("error", Image.DecompressionBombWarning)

MAX_IMAGE_BYTES = 4 * 1024**2


def decode_image(encoded: str) -> Image.Image:
    data = base64.b64decode(encoded, validate=True)
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError("Размер изображения превышает 4 МиБ.")
    with Image.open(io.BytesIO(data)) as image:
        if image.format not in ("JPEG", "PNG", "WEBP") or getattr(image, "n_frames", 1) != 1:
            raise ValueError("Используйте статичное изображение JPG, PNG или WebP.")
        if image.width * image.height > Image.MAX_IMAGE_PIXELS or max(image.size) > 8192:
            raise ValueError("Разрешение изображения превышает предел 16 МП / 8192 px.")
        image.load()
        result = ImageOps.exif_transpose(image).convert("RGB")
        result.thumbnail((2048, 2048))
        return result


def encode_jpeg(image: Image.Image) -> str:
    out = io.BytesIO()
    image.save(out, format="JPEG", quality=88)
    return base64.b64encode(out.getvalue()).decode()


def render_annotated_image(
    image: Image.Image,
    detections: list[dict],
    plan: dict,
    metrics: dict,
    polygons=None,
) -> dict:
    counts = {name: 0 for name in plan.get("categories", [])}
    for item in detections:
        counts[item["category"]] = counts.get(item["category"], 0) + 1

    language = plan.get("language", "ru")
    boxes_img = draw_boxes(image, detections, language=language)
    masks_img = None
    if plan.get("show_masks") and polygons is not None:
        if plan.get("render_style", "outline") == "outline":
            masks_img = outlines(image, polygons, len(detections))
        else:
            masks_img = filled(
                image,
                polygons,
                len(detections),
                plan.get("fill_color", "#46dc8c"),
            )
        masks_img = labels(masks_img, detections, language=language)

    return {
        **metrics,
        "width": image.width,
        "height": image.height,
        "detections": detections,
        "counts": counts,
        "boxes_image": encode_jpeg(boxes_img),
        "masks_image": encode_jpeg(masks_img) if masks_img else None,
    }


def _filter_by_categories(detections: list[dict], categories: list[str]) -> list[dict]:
    if not categories:
        return detections
    wanted = {c.lower().strip() for c in categories}
    filtered = [d for d in detections if d["category"].lower() in wanted]
    for idx, item in enumerate(filtered):
        item["id"] = idx
    return filtered


def run_yolo_on_image(
    image: Image.Image,
    plan: dict,
    *,
    weights_path: str = "yolov8n.pt",
    device: str = "cpu",
    conf: float = 0.25,
) -> dict:
    from ultralytics import YOLO

    if not Path(weights_path).is_file():
        raise FileNotFoundError(f"YOLO weights not found: {weights_path}")

    started = perf_counter()
    model = YOLO(weights_path)
    begin = perf_counter()
    result = model.predict(
        image,
        imgsz=640,
        conf=conf,
        iou=0.7,
        max_det=100,
        device=device,
        verbose=False,
    )[0]
    inference_ms = round((perf_counter() - begin) * 1000)

    raw_detections = [
        {
            "id": index,
            "category": str(result.names[int(box.cls.item())]).lower(),
            "confidence": round(float(box.conf.item()), 4),
            "box": [round(float(v), 2) for v in box.xyxy[0].tolist()],
        }
        for index, box in enumerate(result.boxes)
    ]
    detections = _filter_by_categories(raw_detections, plan.get("categories", []))
    polygons = result.masks.xy if getattr(result, "masks", None) is not None else None
    metrics = {
        "device": device,
        "inference_ms": inference_ms,
        "total_ms": round((perf_counter() - started) * 1000),
    }
    return render_annotated_image(image, detections, plan, metrics, polygons=polygons)


def main() -> None:
    model = None
    loaded_weights = None
    for line in sys.stdin:
        try:
            started = perf_counter()
            request = json.loads(line)
            op = request.get("op", "detect")
            image = decode_image(request["image"])
            if op == "prepare":
                print(
                    json.dumps(
                        {"image": encode_jpeg(image), "width": image.width, "height": image.height}
                    ),
                    flush=True,
                )
                continue

            plan = request.get("plan", {})
            device = request.get("device", "cpu")
            weights = request.get("weights", "yolov8n.pt")
            with redirect_stdout(sys.stderr):
                from ultralytics import YOLO

                if model is None or loaded_weights != weights:
                    if not Path(weights).is_file():
                        raise FileNotFoundError(weights)
                    model = YOLO(weights)
                    loaded_weights = weights

                begin = perf_counter()
                result = model.predict(
                    image,
                    imgsz=640,
                    conf=0.25,
                    iou=0.7,
                    max_det=100,
                    device=device,
                    verbose=False,
                )[0]
                inference_ms = round((perf_counter() - begin) * 1000)
                detections = [
                    {
                        "id": index,
                        "category": str(result.names[int(box.cls.item())]).lower(),
                        "confidence": round(float(box.conf.item()), 4),
                        "box": [round(float(v), 2) for v in box.xyxy[0].tolist()],
                    }
                    for index, box in enumerate(result.boxes)
                ]
                detections = _filter_by_categories(detections, plan.get("categories", []))
                polygons = result.masks.xy if getattr(result, "masks", None) is not None else None
                metrics = {
                    "device": device,
                    "inference_ms": inference_ms,
                    "total_ms": round((perf_counter() - started) * 1000),
                }
                output = render_annotated_image(image, detections, plan, metrics, polygons=polygons)
            print(json.dumps(output), flush=True)
        except (
            ValueError,
            UnidentifiedImageError,
            Image.DecompressionBombError,
            Image.DecompressionBombWarning,
        ) as error:
            print(json.dumps({"error": {"code": "invalid_image", "message": str(error)[:200]}}), flush=True)
        except Exception as error:
            print(
                json.dumps(
                    {
                        "error": {
                            "code": "vision_inference_failed",
                            "message": f"{type(error).__name__}: {str(error)[:200]}",
                        }
                    }
                ),
                flush=True,
            )
            return


if __name__ == "__main__":
    main()
