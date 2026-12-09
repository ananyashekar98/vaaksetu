import csv
import io
import json
import threading
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from . import stt
from .db import Base, engine, get_db
from .models import Transcription
from .schemas import Page, TranscriptionCreate, TranscriptionOut, TranscriptionUpdate
from .stream import StreamSession

STATIC_DIR = Path(__file__).resolve().parent.parent / "frontend"


@asynccontextmanager
async def lifespan(_: FastAPI):
    Base.metadata.create_all(engine)
    if os.getenv("PRELOAD_MODEL", "1") != "0":
        threading.Thread(target=stt.preload, daemon=True).start()
    yield


app = FastAPI(title="VaakSetu", version="1.0.0", lifespan=lifespan)


def _words(text: str) -> int:
    return len(text.split())


# --------------------------------------------------------------------- health
@app.get("/api/health")
def health():
    return {"status": "ok", "model": stt.MODEL_NAME, "model_ready": stt.is_ready()}


# ----------------------------------------------------------------------- CRUD
@app.post("/api/transcriptions", response_model=TranscriptionOut, status_code=201)
def create(payload: TranscriptionCreate, db: Session = Depends(get_db)):
    row = Transcription(**payload.model_dump(), word_count=_words(payload.text))
    db.add(row)
    db.commit()
    return row


@app.get("/api/transcriptions", response_model=Page)
def list_(
    q: str | None = None,
    language: str | None = None,
    page: int = Query(1, ge=1),
    page_size: int = Query(10, ge=1, le=100),
    db: Session = Depends(get_db),
):
    stmt = select(Transcription)
    if q:
        like = f"%{q}%"
        stmt = stmt.where(or_(Transcription.text.ilike(like), Transcription.title.ilike(like)))
    if language:
        stmt = stmt.where(Transcription.language == language)
    total = db.scalar(select(func.count()).select_from(stmt.subquery())) or 0
    items = db.scalars(
        stmt.order_by(Transcription.created_at.desc(), Transcription.id.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
    ).all()
    return Page(items=items, total=total, page=page, page_size=page_size)


@app.get("/api/transcriptions/export.csv")
def export_csv(db: Session = Depends(get_db)):
    rows = db.scalars(select(Transcription).order_by(Transcription.created_at.desc())).all()
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["id", "title", "language", "source", "duration_sec", "words", "created_at", "text"])
    for r in rows:
        writer.writerow([r.id, r.title, r.language, r.source, r.duration_sec, r.word_count,
                         r.created_at.isoformat(), r.text])
    # BOM so Excel opens Devanagari correctly
    data = "﻿" + buf.getvalue()
    return StreamingResponse(
        iter([data]),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="transcriptions.csv"'},
    )


@app.get("/api/transcriptions/{item_id}", response_model=TranscriptionOut)
def read(item_id: int, db: Session = Depends(get_db)):
    row = db.get(Transcription, item_id)
    if not row:
        raise HTTPException(404, "Transcription not found")
    return row


@app.put("/api/transcriptions/{item_id}", response_model=TranscriptionOut)
def update(item_id: int, payload: TranscriptionUpdate, db: Session = Depends(get_db)):
    row = db.get(Transcription, item_id)
    if not row:
        raise HTTPException(404, "Transcription not found")
    for field, value in payload.model_dump(exclude_unset=True).items():
        if value is not None:
            setattr(row, field, value)
    row.word_count = _words(row.text)
    db.commit()
    return row


@app.delete("/api/transcriptions/{item_id}", status_code=204)
def delete(item_id: int, db: Session = Depends(get_db)):
    row = db.get(Transcription, item_id)
    if not row:
        raise HTTPException(404, "Transcription not found")
    db.delete(row)
    db.commit()


@app.get("/api/stats")
def stats(db: Session = Depends(get_db)):
    total = db.scalar(select(func.count(Transcription.id))) or 0
    words = db.scalar(select(func.coalesce(func.sum(Transcription.word_count), 0))) or 0
    seconds = db.scalar(select(func.coalesce(func.sum(Transcription.duration_sec), 0.0))) or 0.0
    by_lang = db.execute(
        select(Transcription.language, func.count()).group_by(Transcription.language)
    ).all()
    return {
        "total": total,
        "words": int(words),
        "minutes": round(float(seconds) / 60, 1),
        "languages": {lang: n for lang, n in by_lang},
    }


# ------------------------------------------------------------------ streaming
@app.websocket("/ws/transcribe")
async def ws_transcribe(ws: WebSocket):
    await ws.accept()
    session = StreamSession(ws)
    await session.send({"type": "ready", "model_ready": stt.is_ready()})
    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if msg.get("bytes") is not None:
                await session.feed(msg["bytes"])
            elif msg.get("text"):
                try:
                    await session.control(json.loads(msg["text"]))
                except json.JSONDecodeError:
                    continue
    except WebSocketDisconnect:
        pass


# Static frontend must be mounted last so it doesn't shadow /api and /ws.
app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="frontend")
