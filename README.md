**Live demo:** https://vaaksetu-o3le.onrender.com (free tier: the first load after idle takes about a minute to wake up)
# VaakSetu (वाक्‌सेतु) — real-time Hindi + English speech-to-text

Speak a sentence that mixes Hindi and English and watch it being transcribed live.
Every recording is stored in PostgreSQL and managed from a dashboard (create, read, update, delete, search, export).

> *Vaak* = speech, *Setu* = bridge: a bridge between how Indians actually speak and clean text.

## Highlights

- **Open-source, self-hosted STT**: [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (Whisper on CTranslate2, int8 on CPU). No paid API, no data leaves your server.
- **True streaming**: the browser streams 16 kHz PCM over a WebSocket. The server uses an adaptive-noise VAD to split speech into utterances, sends **interim** text about every second (greedy decoding, low latency) and **commits** each sentence with beam search once you pause.
- **Code-switching modes**: Auto-detect per sentence, *Hinglish* (Hindi written in Roman letters), Hindi (Devanagari + English words), English.
- **Dashboard**: stats, search, pagination, create / edit / delete, copy, CSV export (Excel-safe UTF-8 with Devanagari).
- **PostgreSQL** via SQLAlchemy 2.0 (falls back to SQLite for zero-setup dev).
- Single Docker image, one-command Postgres via docker-compose, automated tests (CRUD + WebSocket protocol).

## Architecture

```
Browser (mic → AudioWorklet → int16 PCM 16 kHz)
   │  WebSocket /ws/transcribe
   ▼
FastAPI ── StreamSession (VAD, utterance buffer) ── faster-whisper (single worker thread)
   │  REST /api/transcriptions  (CRUD, search, stats, CSV)
   ▼
PostgreSQL  (table: transcriptions)
```

| Path | Purpose |
|---|---|
| `app/main.py` | REST API, WebSocket endpoint, static hosting |
| `app/stream.py` | Streaming session: VAD, partial/final logic |
| `app/stt.py` | Whisper model loading and decoding options |
| `app/models.py`, `db.py`, `schemas.py` | DB layer and validation |
| `frontend/` | Vanilla JS UI (no build step), AudioWorklet |
| `tests/` | pytest suite |

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # optional; without DATABASE_URL it uses SQLite
uvicorn app.main:app --reload --port 7860
```

Open http://localhost:7860 (microphone access works on `localhost` and on HTTPS only).
The first start downloads the Whisper model (~460 MB for `small`).

### With PostgreSQL + Docker

```bash
docker compose up --build
```

### Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

## API

| Method | Route | Description |
|---|---|---|
| POST | `/api/transcriptions` | Create |
| GET | `/api/transcriptions?q=&page=&page_size=&language=` | List with search + pagination |
| GET | `/api/transcriptions/{id}` | Read |
| PUT | `/api/transcriptions/{id}` | Update title / text / language |
| DELETE | `/api/transcriptions/{id}` | Delete |
| GET | `/api/transcriptions/export.csv` | CSV export |
| GET | `/api/stats` | Totals, words, minutes, language split |
| GET | `/api/health` | Status + whether the model is loaded |
| WS | `/ws/transcribe` | Audio streaming (protocol documented in `app/stream.py`) |

## Deploy (free)

**Database**: create a free Postgres on [Neon](https://neon.tech) or [Supabase](https://supabase.com) and copy its connection string.

**App**: Hugging Face Spaces (Docker, free 16 GB RAM, HTTPS so the mic works).

1. Create a Space, SDK = **Docker**.
2. Add this block at the very top of the Space's `README.md`:
   ```yaml
   ---
   title: VaakSetu
   sdk: docker
   app_port: 7860
   ---
   ```
3. Space → Settings → Secrets: add `DATABASE_URL` (your Neon/Supabase string).
4. Push this repo to the Space (`git remote add space https://huggingface.co/spaces/<you>/vaaksetu && git push space main`).

Any Docker host (Render, Railway, Fly.io, a VM) works the same way: set `DATABASE_URL` and expose port 7860.

## Tuning accuracy

- `WHISPER_MODEL=medium` or `large-v3` (with `WHISPER_DEVICE=cuda`, `WHISPER_COMPUTE=float16`) gives the best Hindi/English code-switching.
- *Hinglish* mode steers Whisper's output script with a Roman-script prompt (`app/stt.py`); results vary by speaker and model size, so try Auto if a sentence looks off.

## Limitations / next steps

- Whisper detects one language per utterance, so very rapid word-level switching depends on the model's own code-switching ability.
- No authentication yet: add a user table and JWT to make histories private per user.
- Interim results re-decode the current utterance (capped at 25 s); a chunked/streaming decoder would cut compute further.
