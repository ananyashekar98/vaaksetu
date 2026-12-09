import numpy as np
import pytest

from app import stt


@pytest.fixture(autouse=True)
def groq_mode(monkeypatch):
    monkeypatch.setattr(stt, "BACKEND", "groq")
    monkeypatch.setattr(stt, "GROQ_API_KEY", "test-key")


AUDIO = np.zeros(16000 * 3, dtype=np.float32)


def test_wav_encoding_is_valid():
    import io
    import wave

    with wave.open(io.BytesIO(stt._wav_bytes(AUDIO)), "rb") as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1
        assert w.getnframes() == len(AUDIO)


def test_manual_language_passes_code_and_prompt(monkeypatch):
    seen = {}

    def fake(wav, lang, prompt, retry):
        seen.update(lang=lang, prompt=prompt)
        return {"text": " ನಮಸ್ಕಾರ ", "language": "kannada"}

    monkeypatch.setattr(stt, "_groq_request", fake)
    text, label, _ = stt.transcribe(AUDIO, "kn", final=True)
    assert text == "ನಮಸ್ಕಾರ" and label == "kn"
    assert seen["lang"] == "kn" and seen["prompt"]


def test_auto_redoes_misdetected_language_as_hindi(monkeypatch):
    calls = []

    def fake(wav, lang, prompt, retry):
        calls.append(lang)
        if lang is None:
            return {"text": "garbage", "language": "urdu"}
        return {"text": "आज meeting है", "language": "hindi"}

    monkeypatch.setattr(stt, "_groq_request", fake)
    text, label, _ = stt.transcribe(AUDIO, "auto", final=True)
    assert calls == [None, "hi"] and label == "hi" and text.startswith("आज")


def test_doubtful_interim_text_is_dropped(monkeypatch):
    monkeypatch.setattr(stt, "_groq_request", lambda *a, **k: {"text": "x", "language": "urdu"})
    text, _, _ = stt.transcribe(AUDIO, "auto", final=False)
    assert text == ""


def test_missing_key_raises(monkeypatch):
    monkeypatch.setattr(stt, "GROQ_API_KEY", "")
    with pytest.raises(RuntimeError):
        stt.transcribe(AUDIO, "en", final=True)
