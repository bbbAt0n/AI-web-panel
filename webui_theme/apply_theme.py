"""
Применение и откат пользовательской темы оформления для Open WebUI (Лабораторная работа 1).

Использование:
    python apply_theme.py           # Применить тему
    python apply_theme.py --restore # Восстановить стандартные файлы
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
import time
from pathlib import Path

THEME_DIR = Path(__file__).resolve().parent
DEFAULT_OPENWEBUI_ROOT = Path(
    os.getenv("OPENWEBUI_ROOT", r"C:\open-webui\venv\Lib\site-packages\open_webui")
)


def apply_theme(openwebui_root: Path = DEFAULT_OPENWEBUI_ROOT) -> None:
    custom_css_src = THEME_DIR / "custom.css"
    loader_js_src = THEME_DIR / "loader.js"

    if not custom_css_src.is_file() or not loader_js_src.is_file():
        print("[ERROR] Отсутствуют custom.css или loader.js в каталоге темы.")
        sys.exit(1)

    static_target_dirs = [
        openwebui_root / "static",
        openwebui_root / "frontend" / "static",
    ]
    index_html = openwebui_root / "frontend" / "index.html"

    for target_dir in static_target_dirs:
        if not target_dir.is_dir():
            continue
        for name, src in [("custom.css", custom_css_src), ("loader.js", loader_js_src)]:
            target_file = target_dir / name
            backup_file = target_dir / f"{name}.bak"
            if target_file.exists() and not backup_file.exists():
                shutil.copy2(target_file, backup_file)
            shutil.copy2(src, target_file)
            print(f"[COPIED] -> {target_file} ({target_file.stat().st_size} bytes)")

    if index_html.is_file():
        content = index_html.read_text(encoding="utf-8")
        backup_index = index_html.with_suffix(".html.bak")
        if not backup_index.exists():
            backup_index.write_text(content, encoding="utf-8")

        timestamp = int(time.time())
        tag = (
            f'\t\t<link rel="stylesheet" href="/static/custom.css?v={timestamp}" />\n'
            f'\t\t<script src="/static/loader.js?v={timestamp}" defer></script>\n'
            f"\t</head>"
        )

        content = re.sub(
            r'\t*<link rel="stylesheet" href="/static/custom\.css\?v=[^"]*" />\n*',
            "",
            content,
        )
        content = re.sub(
            r'\t*<script src="/static/loader\.js\?v=[^"]*" defer></script>\n*',
            "",
            content,
        )

        content = content.replace("</head>", tag, 1)
        index_html.write_text(content, encoding="utf-8")
        print(f"[PATCHED] Обновлён {index_html.name} (v={timestamp})")

    print("\n[SUCCESS] Тема AI Web Panel успешно применена. Откройте http://127.0.0.1:3000/")


def restore_defaults(openwebui_root: Path = DEFAULT_OPENWEBUI_ROOT) -> None:
    static_target_dirs = [
        openwebui_root / "static",
        openwebui_root / "frontend" / "static",
    ]
    index_html = openwebui_root / "frontend" / "index.html"

    for target_dir in static_target_dirs:
        if not target_dir.is_dir():
            continue
        for name in ["custom.css", "loader.js"]:
            target_file = target_dir / name
            backup_file = target_dir / f"{name}.bak"
            if backup_file.exists():
                shutil.copy2(backup_file, target_file)
            else:
                target_file.write_text("", encoding="utf-8")
            print(f"[RESTORED] {target_file}")

    if index_html.is_file():
        backup_index = index_html.with_suffix(".html.bak")
        if backup_index.exists():
            shutil.copy2(backup_index, index_html)
            print(f"[RESTORED] {index_html.name}")

    print("\n[SUCCESS] Стандартная тема Open WebUI восстановлена.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Управление темой Open WebUI")
    parser.add_argument(
        "--restore", action="store_true", help="Восстановить стандартные файлы Open WebUI"
    )
    args = parser.parse_args()

    if args.restore:
        restore_defaults()
    else:
        apply_theme()
