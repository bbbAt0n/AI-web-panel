# AI Web Panel — Учебный проект (Лабораторные работы 1–5)

Единая веб-панель и FastAPI-бэкенд для работы с локальными нейросетями через Ollama, векторным поиском RAG, распознаванием и синтезом речи, детекцией объектов на фото (YOLO) и генерацией говорящего видео (lipsync).

## Структура проекта

- `webui_theme/` — тема оформления и скрипт загрузки для Open WebUI (Лабораторная работа 1)
- `frontend/` — клиентское веб-приложение на React + TypeScript + Vite (вкладки: Чат и RAG, Голос STT/TTS, Детекция YOLO, Видео и Lipsync)
- `backend/ai_web_panel/` — единый Python-пакет на FastAPI:
  - **Лаб. 1 (WebUI + LLM Gateway):** `gateway.py`, `ollama.py`, `api.py`, `model_policy.json`, `errors.py`
  - **Лаб. 2 (RAG с контекстом):** `rag.py`, `scripts/update_rag_model.py`, `data/sample_docs/`
  - **Лаб. 3 (Голос STT/TTS):** `stt.py`, `tts.py`, `audio.py`, `speech_text.py`, `voice_worker.py`, `pronunciation_rules.json`
  - **Лаб. 4 (Детекция объектов YOLO):** `vision_detect.py`, `vision_worker.py`, `annotation_render.py`
  - **Лаб. 5 (Видео и Lipsync):** `lipsync.py`, `video_workflows.py`
- `tests/` — модульные тесты (`pytest`) для всех пяти модулей

## Быстрый запуск

### 1. Бэкенд (Python 3.11+)

```bash
pip install -r requirements.txt
uvicorn ai_web_panel.gateway:app --host 127.0.0.1 --port 11435
```

### 2. Фронтенд (Vite + React)

```bash
cd frontend
npm install
npm run dev
```

### 3. Тестирование

```bash
pytest tests/
```

## Применение темы Open WebUI (Лаб. 1)

```bash
python webui_theme/apply_theme.py
# Для отката к стандартным стилям:
python webui_theme/apply_theme.py --restore
```
