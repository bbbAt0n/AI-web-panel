"""Отрисовка ограничивающих рамок (bounding boxes), контуров и подписей классов YOLO."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageColor, ImageDraw, ImageFont

RU_LABELS = {
    "person": "Человек",
    "car": "Автомобиль",
    "truck": "Грузовик",
    "bus": "Автобус",
    "bicycle": "Велосипед",
    "motorcycle": "Мотоцикл",
    "traffic light": "Светофор",
    "license plate": "Номерной знак",
    "dog": "Собака",
    "cat": "Кошка",
    "tree": "Дерево",
    "helmet": "Каска",
    "laptop": "Ноутбук",
    "cell phone": "Телефон",
    "cup": "Чашка",
}

BOX_PALETTE = [
    (16, 185, 129),
    (59, 130, 246),
    (245, 158, 11),
    (239, 68, 68),
    (168, 85, 247),
]


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for candidate in (
        Path("config/Ultralytics/Arial.ttf"),
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ):
        if candidate.is_file():
            try:
                return ImageFont.truetype(str(candidate), size)
            except OSError:
                continue
    return ImageFont.load_default()


def outlines(image: Image.Image, polygons, expected: int) -> Image.Image:
    if expected and (polygons is None or len(polygons) != expected):
        raise ValueError("Контуры сегментации недоступны для найденных объектов.")
    output = image.copy()
    draw = ImageDraw.Draw(output)
    width = max(2, round(min(image.size) / 200))
    for polygon in polygons or []:
        points = [(float(point[0]), float(point[1])) for point in polygon]
        if len(points) < 3:
            raise ValueError("У найденного объекта некорректный контур сегментации.")
        draw.line(points + [points[0]], fill=(70, 220, 140), width=width, joint="curve")
    return output


def filled(image: Image.Image, polygons, expected: int, color: str) -> Image.Image:
    outlines(image, polygons, expected)
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer, "RGBA")
    rgb = ImageColor.getrgb(color)
    for polygon in polygons or []:
        points = [(float(p[0]), float(p[1])) for p in polygon]
        draw.polygon(points, fill=(*rgb, 100))
    return Image.alpha_composite(image.convert("RGBA"), layer).convert("RGB")


def draw_boxes(image: Image.Image, detections: list[dict], language: str = "ru") -> Image.Image:
    """Рисует прямоугольные рамки и подписи классов с уверенностью на фото."""
    result = image.copy()
    draw = ImageDraw.Draw(result)
    stroke = max(2, round(min(image.size) / 220))
    for idx, item in enumerate(detections):
        x1, y1, x2, y2 = [float(v) for v in item["box"]]
        color = BOX_PALETTE[idx % len(BOX_PALETTE)]
        draw.rectangle((x1, y1, x2, y2), outline=color, width=stroke)
    return labels(result, detections, language=language)


def labels(image: Image.Image, detections: list[dict], language: str = "ru") -> Image.Image:
    result = image.copy()
    draw = ImageDraw.Draw(result)
    font = _load_font(max(13, round(min(image.size) / 38)))
    for item in detections:
        cat = item["category"]
        base_label = RU_LABELS.get(cat, cat.capitalize()) if language == "ru" else cat.capitalize()
        conf = item.get("confidence")
        text = f"{base_label} {conf:.2f}" if isinstance(conf, (int, float)) else base_label
        bbox = draw.textbbox((0, 0), text, font=font)
        w = bbox[2] - bbox[0] + 10
        h = bbox[3] - bbox[1] + 8
        x = max(0, min(round(item["box"][0]), max(0, image.width - w)))
        y = max(0, round(item["box"][1]) - h)
        draw.rectangle((x, y, x + w, y + h), fill=(24, 38, 32))
        draw.text((x + 5, y + 4 - bbox[1]), text, font=font, fill=(255, 255, 255))
    return result
