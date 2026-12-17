"""Сервис детекции объектов на фото (YOLO) и разбора пользовательских запросов."""

from __future__ import annotations

import asyncio
import base64
import binascii
import os
from pathlib import Path
import re
from typing import Callable

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .errors import PanelError
from .vision_worker import decode_image, render_annotated_image, run_yolo_on_image

BACKEND_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = Path(os.getenv("YOLO_WEIGHTS_PATH", str(BACKEND_ROOT / ".models" / "vision" / "yolov8n.pt")))
MAX_IMAGE = 4 * 1024**2

RU_CATEGORY_PATTERNS = {
    "license plate": r"номер(?:ной знак|ные знаки)?(?: автомобиля| машины)?|госномер(?:а)?",
    "person": r"люд(?:и|ей|ям|ьми|ях)|человек(?:а|у|ом|е|и|ов|ам|ами|ах)?",
    "car": r"машин(?:а|ы|у|е|ой|ам|ами|ах)?|автомобил(?:ь|я|и|ей|ю|ем|е|ям|ями|ях)",
    "truck": r"грузовик(?:и|а|ов|у|ом|е|ам|ами|ах)?|фур(?:а|ы|у|е|ой)?",
    "bus": r"автобус(?:ы|а|ов|у|ом|е|ам|ами|ах)?",
    "bicycle": r"велосипед(?:ы|а|ов|у|ом|е|ам|ами|ах)?",
    "motorcycle": r"мотоцикл(?:ы|а|ов|у|ом|е|ам|ами|ах)?",
    "dog": r"собак(?:а|и|у|е|ой|ам|ами|ах)?",
    "cat": r"кошк(?:а|и|у|е|ой|ам|ами|ах)|кошек|кот(?:ы|а|ов|у|ом|е|ам|ами|ах)?",
    "laptop": r"ноутбук(?:и|а|ов|у|ом|е|ам|ами|ах)?",
    "cell phone": r"телефон(?:ы|а|ов|у|ом|е|ам|ами|ах)?",
}

EN_CATEGORY_PATTERNS = {
    "license plate": r"(?:vehicle )?(?:license|number) plates?",
    "person": r"people|persons?|humans?",
    "car": r"cars?",
    "truck": r"trucks?",
    "bus": r"buses|bus",
    "bicycle": r"bicycles?|bikes?",
    "motorcycle": r"motorcycles?",
    "dog": r"dogs?",
    "cat": r"cats?",
    "laptop": r"laptops?",
    "cell phone": r"cell ?phones?|phones?",
}


def annotation_style(text: str) -> str | None:
    if re.search(r"зал(?:ей|ить|ив)|закрас|заполни|\b(?:fill|paint|colorize)\b", text, re.I):
        return "mask"
    if re.search(r"рамк|прямоугольн|\bbox(?:es)?\b|bounding", text, re.I):
        return "boxes"
    if re.search(r"обвед|обвести|контур|\b(?:outlines?|contours?|trace)\b", text, re.I):
        return "outline"
    if re.search(r"маск|сегмент|\b(?:masks?|segment\w*)\b", text, re.I):
        return "mask"
    return None


def request_language(text: str) -> str:
    return "ru" if re.search(r"[а-яё]", text or "", re.I) else "en"


class DetectionPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    task: str = Field(pattern="^(detect|count|presence)$")
    categories: list[str] = Field(min_length=1, max_length=8)
    show_masks: bool = False
    language: str = "ru"

    @field_validator("categories")
    @classmethod
    def categories_valid(cls, values: list[str]) -> list[str]:
        if any(not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9 -]{0,63}", v) for v in values):
            raise ValueError("Use short English object categories.")
        return list(dict.fromkeys(v.lower().strip() for v in values))


def simple_plan(text: str) -> DetectionPlan:
    """Извлекает целевые классы объектов из русского или английского запроса."""
    low = (text or "").lower()
    categories: list[str] = []
    for table in (RU_CATEGORY_PATTERNS, EN_CATEGORY_PATTERNS):
        for label, pattern in table.items():
            if re.search(r"\b(?:" + pattern + r")\b", low):
                if label not in categories:
                    categories.append(label)
    if not categories:
        categories = ["person", "car", "truck", "bus"]

    task = (
        "count"
        if re.search(r"посчита|сколько|\bcount\b|how many", low)
        else "presence"
        if re.search(r"\bесть\b|are there", low)
        else "detect"
    )
    style = annotation_style(text or "")
    return DetectionPlan(
        task=task,
        categories=categories,
        show_masks=style in ("outline", "mask"),
        language=request_language(text),
    )


def result_summary(task: str, counts: dict[str, int], language: str) -> str:
    total = sum(counts.values())
    if not total:
        return "Запрошенные объекты на фото не найдены." if language == "ru" else "No requested objects found."
    ru_names = {
        "person": "люди",
        "car": "автомобили",
        "truck": "грузовики",
        "bus": "автобусы",
        "bicycle": "велосипеды",
        "motorcycle": "мотоциклы",
        "dog": "собаки",
        "cat": "кошки",
    }
    if task == "presence":
        return "Да, объекты обнаружены." if language == "ru" else "Yes, objects detected."
    parts = [
        f"{ru_names.get(name, name) if language == 'ru' else name}: {num}"
        for name, num in counts.items()
        if num > 0
    ]
    return "; ".join(parts) + "."


class VisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    image: str = Field(min_length=1, max_length=MAX_IMAGE * 4 // 3 + 16)
    text: str = Field(default="Найди машины и людей на фото", max_length=2000)

    @field_validator("image")
    @classmethod
    def image_valid(cls, value: str) -> str:
        raw = value.split(",", 1)[1] if value.startswith("data:") and "," in value else value
        try:
            data = base64.b64decode(raw, validate=True)
        except (ValueError, binascii.Error) as exc:
            raise ValueError("Некорректное base64-кодирование изображения.") from exc
        if len(data) > MAX_IMAGE:
            raise ValueError("Размер изображения превышает 4 МиБ.")
        if not (
            data.startswith(b"\xff\xd8\xff")
            or data.startswith(b"\x89PNG\r\n\x1a\n")
            or (data[:4] == b"RIFF" and data[8:12] == b"WEBP")
        ):
            raise ValueError("Поддерживаются только JPG, PNG или WebP.")
        return raw


class VisionService:
    """Сервис детекции объектов на фотографиях через YOLO."""

    def __init__(
        self,
        weights_path: Path = DEFAULT_WEIGHTS,
        device: str | None = None,
        detector: Callable | None = None,
    ):
        self.weights_path = Path(weights_path)
        self.device = device or os.getenv("VISION_DEVICE", "cpu")
        if self.device not in ("cpu", "cuda:0"):
            raise ValueError("VISION_DEVICE must be cpu or cuda:0")
        self.detector = detector

    def health(self) -> dict:
        ready = self.detector is not None or self.weights_path.is_file()
        return {
            "ready": ready,
            "model": self.weights_path.name,
            "weights_path": str(self.weights_path),
            "device": self.device,
        }

    async def detect(self, payload: VisionRequest) -> dict:
        plan = simple_plan(payload.text)
        plan_dict = plan.model_dump()
        image = await asyncio.to_thread(decode_image, payload.image)

        if self.detector is not None:
            detections = await asyncio.to_thread(self.detector, image, plan_dict)
            output = await asyncio.to_thread(
                render_annotated_image,
                image,
                detections,
                plan_dict,
                {"device": self.device, "inference_ms": 0, "total_ms": 0},
            )
        else:
            if not self.weights_path.is_file():
                raise PanelError(
                    "vision_model_missing",
                    f"Веса YOLO не найдены: {self.weights_path.name}",
                    503,
                )
            output = await asyncio.to_thread(
                run_yolo_on_image,
                image,
                plan_dict,
                weights_path=str(self.weights_path),
                device=self.device,
            )

        output["plan"] = plan_dict
        output["summary"] = result_summary(plan.task, output["counts"], plan.language)
        return output
