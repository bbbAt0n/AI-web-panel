"""Подготовка и нормализация русского текста для синтеза речи (TTS)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

from .errors import PanelError

RULES_PATH = Path(__file__).with_name("pronunciation_rules.json")
PROTECTED = re.compile(
    r"```[\s\S]*?(?:```|\Z)|`[^`\n]*(?:`|$)|https?://[^\s<>]+",
    re.IGNORECASE | re.MULTILINE,
)
LATIN_TERM = re.compile(r"(?<!\w)[A-Za-z][A-Za-z0-9_-]*(?!\w)")


def load_rules(path: Path = RULES_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def normalize_for_tts(text: str, config: dict | None = None) -> dict:
    """Применяет словарь замен технических терминов без изменения исходного текста."""
    if not isinstance(text, str):
        raise TypeError("TTS text must be a string")
    config = load_rules() if config is None else config
    if config.get("schema_version") != 1 or config.get("language") != "ru":
        raise ValueError("Unsupported pronunciation configuration")
    rules = [r for r in config["rules"] if r.get("enabled", True)]
    ids = [r["id"] for r in rules]
    if len(ids) != len(set(ids)):
        raise ValueError("Pronunciation rule IDs must be unique")
    expression = "|".join(
        f'(?P<r{i}>(?<!\\w)(?:{r["pattern"]})(?!\\w))'
        for i, r in enumerate(rules)
    )
    matcher = re.compile(expression, re.IGNORECASE) if rules else None
    edits: list[dict] = []
    unresolved: set[str] = set()
    parts: list[str] = []

    def transform(segment: str, offset: int) -> str:
        def replace(match: re.Match) -> str:
            rule = rules[int(match.lastgroup[1:])]
            edits.append(
                {
                    "rule_id": rule["id"],
                    "start": offset + match.start(),
                    "end": offset + match.end(),
                    "source": match.group(),
                    "replacement": rule["replacement"],
                }
            )
            return rule["replacement"]

        output = matcher.sub(replace, segment) if matcher else segment
        unresolved.update(LATIN_TERM.findall(output))
        return output

    cursor = 0
    for protected in PROTECTED.finditer(text):
        parts.append(transform(text[cursor : protected.start()], cursor))
        parts.append(protected.group())
        cursor = protected.end()
    parts.append(transform(text[cursor:], cursor))
    return {
        "original_text": text,
        "tts_text": "".join(parts),
        "applied_rules": edits,
        "unresolved_terms": sorted(unresolved),
        "rules_sha256": hashlib.sha256(
            json.dumps(config, ensure_ascii=False, sort_keys=True).encode()
        ).hexdigest(),
    }


def prepare_speech(original: str, normalize: bool = True, chunk_chars: int = 240) -> dict:
    """Очищает Markdown/код/ссылки и разбивает текст на короткие фрагменты для озвучки."""
    text = re.sub(r"<think>.*?(?:</think>|$)", "", original, flags=re.S | re.I)
    text = re.sub(r"```.*?(?:```|$)", " ", text, flags=re.S)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"https?://\S+|www\.\S+|\[\d+(?:[ ,;–-]\d+)*\]|【[^】]*】", " ", text)
    text = re.sub(r"(?m)^\s*(?:#{1,6}\s*|[-*+]\s+|\d+\.\s+|>\s*)", "", text)
    text = re.sub(r"[`*_~]", "", text)
    text = re.sub(r"(?im)^\s*(?:Источники|Sources|References)\s*:[\s\S]*$", "", text)
    cleaned = " ".join(text.split()).strip()
    if not cleaned:
        raise PanelError("no_speakable_text", "В ответе нет текста для озвучки.", 422)

    normalization = normalize_for_tts(cleaned)
    speech = normalization["tts_text"] if normalize else cleaned
    words = speech.split()
    chunks: list[str] = []
    current = ""
    for word in words:
        if len(word) > chunk_chars:
            raise PanelError("speech_token_too_long", "Слово превышает допустимую длину чанка.", 422)
        if current and len(current) + len(word) + 1 > chunk_chars:
            chunks.append(current)
            current = ""
        current = (current + " " + word).strip()
        if len(current) >= 140 and re.search(r"[.!?…]$", word):
            chunks.append(current)
            current = ""
    if current:
        chunks.append(current)
    if len(chunks) > 12:
        raise PanelError("speech_too_long", "Текст слишком длинный для озвучки (более 12 чанков).", 422)
    return {
        "original_text": original,
        "cleaned_text": cleaned,
        "tts_text": speech,
        "normalized": normalize,
        "normalization": normalization,
        "chunks": chunks,
    }
