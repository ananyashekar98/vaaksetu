import os
import tempfile

# Configure the app BEFORE importing it: throwaway SQLite DB, no model download.
_tmp = tempfile.mkdtemp()
os.environ["DATABASE_URL"] = f"sqlite:///{_tmp}/test.db"
os.environ["PRELOAD_MODEL"] = "0"

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app import stt  # noqa: E402
from app.main import app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_crud_roundtrip(client):
    r = client.post("/api/transcriptions", json={
        "title": "Meeting", "text": "आज की meeting 5 बजे है", "language": "hi", "duration_sec": 4.2})
    assert r.status_code == 201
    item = r.json()
    assert item["word_count"] == 6 and item["source"] == "live"

    assert client.get(f"/api/transcriptions/{item['id']}").json()["text"].startswith("आज")

    r = client.put(f"/api/transcriptions/{item['id']}", json={"text": "updated text here"})
    assert r.status_code == 200 and r.json()["word_count"] == 3

    page = client.get("/api/transcriptions", params={"q": "updated"}).json()
    assert page["total"] == 1 and page["items"][0]["id"] == item["id"]

    assert client.delete(f"/api/transcriptions/{item['id']}").status_code == 204
    assert client.get(f"/api/transcriptions/{item['id']}").status_code == 404


def test_validation_and_404(client):
    assert client.post("/api/transcriptions", json={"text": "   "}).status_code == 422
    assert client.put("/api/transcriptions/99999", json={"text": "x"}).status_code == 404
    assert client.delete("/api/transcriptions/99999").status_code == 404


def test_stats_and_export(client):
    client.post("/api/transcriptions", json={"text": "hello world", "language": "en", "duration_sec": 60})
    s = client.get("/api/stats").json()
    assert s["total"] >= 1 and s["languages"].get("en", 0) >= 1 and s["minutes"] >= 1
    csv_resp = client.get("/api/transcriptions/export.csv")
    assert csv_resp.status_code == 200 and "hello world" in csv_resp.text


def test_websocket_streaming_protocol(client, monkeypatch):
    """Speech burst followed by silence must yield interim + final messages."""
    calls = []

    def fake_transcribe(audio, language="auto", final=True):
        calls.append(final)
        return ("namaste dosto", "hi", 0.99)

    monkeypatch.setattr(stt, "transcribe", fake_transcribe)

    t = np.arange(4096) / 16000
    speech = (np.sin(2 * np.pi * 220 * t) * 0.3 * 32767).astype(np.int16).tobytes()
    silence = np.zeros(4096, dtype=np.int16).tobytes()

    with client.websocket_connect("/ws/transcribe") as ws:
        assert ws.receive_json()["type"] == "ready"
        ws.send_json({"type": "config", "language": "hinglish"})
        for _ in range(6):          # ~1.5 s of speech
            ws.send_bytes(speech)
        for _ in range(4):          # ~1 s silence closes the utterance
            ws.send_bytes(silence)
        ws.send_json({"type": "flush"})

        types = []
        while True:
            m = ws.receive_json()
            types.append(m["type"])
            if m["type"] == "final":
                assert m["text"] == "namaste dosto"
            if m["type"] == "flushed":
                break
    assert "final" in types
    assert True in calls  # beam-search pass ran for the committed utterance
