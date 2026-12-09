"""Speech-to-text engine with two interchangeable backends.

STT_BACKEND=local  (default) faster-whisper, open source, fully self-hosted.
STT_BACKEND=groq   open-source Whisper large-v3-turbo served by Groq's API.
                   Needs almost no RAM/CPU, so it fits free always-on hosting.

The local model is loaded lazily (or preloaded in a background thread at
startup) so importing this module is cheap and tests don't need model weights.
"""
import io
import os
import threading
import time
import wave
from concurrent.futures import ThreadPoolExecutor

import numpy as np

BACKEND = os.getenv("STT_BACKEND", "local").lower()  # "local" | "groq"

# ---- local backend settings
DEVICE = os.getenv("WHISPER_DEVICE", "cpu")
COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE", "int8")

# ---- remote (Groq) backend settings
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "whisper-large-v3-turbo")
GROQ_URL = "https://api.groq.com/openai/v1/audio/transcriptions"

MODEL_NAME = GROQ_MODEL if BACKEND == "groq" else os.getenv("WHISPER_MODEL", "small")

# Local: ONE worker so the model is never used from two threads at once.
# Remote: calls are network-bound, so a few can overlap.
EXECUTOR = ThreadPoolExecutor(
    max_workers=4 if BACKEND == "groq" else 1, thread_name_prefix="stt"
)

_model = None
_lock = threading.Lock()

# Whisper mimics the script of its prompt, so a Roman-script prompt nudges it
# to write Hindi/Kannada speech in Roman letters ("Hinglish"/"Kanglish").
PROMPTS = {
    "hi": "यह एक हिंदी और English मिश्रित बातचीत है।",
    "hinglish": "Haan yaar, main kal office jaa raha hoon, meeting ka agenda share kar dena please.",
    "kn": "ಇದು ಕನ್ನಡ ಮತ್ತು English ಮಿಶ್ರ ಸಂಭಾಷಣೆ.",
    "kanglish": "Naanu naale office ge hogtini, meeting agenda share maadi please.",
}

# Roman-script modes decode with the base language plus a Roman-letter prompt.
ROMAN_MODES = {"hinglish": "hi", "kanglish": "kn"}

_HALLUCINATIONS = {"thank you", "thanks for watching", "you", "bye", "thank you for watching"}

# Auto mode may only choose between these, so Whisper can't "hear" Urdu/Japanese/etc.
AUTO_LANGUAGES = tuple(os.getenv("AUTO_LANGUAGES", "en,hi,kn").split(","))

_NAME_TO_CODE = {"english": "en", "hindi": "hi", "kannada": "kn"}


# --------------------------------------------------------------------- shared
def _language_args(language: str):
    """Map a UI mode to (language_code or None, prompt or None)."""
    if language in ROMAN_MODES:
        return ROMAN_MODES[language], PROMPTS[language]
    if language in ("hi", "kn"):
        return language, PROMPTS[language]
    if language != "auto":
        return language, None
    return None, None


def is_ready() -> bool:
    return BACKEND == "groq" or _model is not None


def preload() -> None:
    if BACKEND == "groq":
        return
    try:
        get_model()
    except Exception as exc:  # pragma: no cover - best effort warm-up
        print(f"[stt] model preload failed: {exc}")


def transcribe(audio: np.ndarray, language: str = "auto", final: bool = True):
    """Transcribe 16 kHz mono float32 audio.

    Returns (text, language_label, confidence). `final=False` is the cheap,
    low-latency interim pass; `final=True` is the accurate committing pass.
    """
    if BACKEND == "groq":
        text, label, conf = _transcribe_groq(audio, language, final)
    else:
        text, label, conf = _transcribe_local(audio, language, final)
    if len(audio) / 16000 < 2.5 and text.lower().strip(" .!?,") in _HALLUCINATIONS:
        text = ""
    return text, label, conf


# ---------------------------------------------------------------------- local
def _pick_language(model, audio):
    try:
        _, _, probs = model.detect_language(audio)
        scores = {lang: p for lang, p in probs if lang in AUTO_LANGUAGES}
        if scores:
            return max(scores, key=scores.get)
    except Exception:
        pass
    return None


def get_model():
    global _model
    if _model is None:
        with _lock:
            if _model is None:
                from faster_whisper import WhisperModel

                _model = WhisperModel(MODEL_NAME, device=DEVICE, compute_type=COMPUTE_TYPE)
    return _model


def _transcribe_local(audio, language, final):
    model = get_model()
    kwargs = dict(
        beam_size=5 if final else 1,
        temperature=0.0,
        condition_on_previous_text=False,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 400},
        no_speech_threshold=0.6,
    )
    lang, prompt = _language_args(language)
    if lang:
        kwargs["language"] = lang
    if prompt:
        kwargs["initial_prompt"] = prompt
    if language == "auto":
        picked = _pick_language(model, audio)
        if picked:
            kwargs["language"] = picked

    segments, info = model.transcribe(audio, **kwargs)
    text = " ".join(s.text.strip() for s in segments).strip()
    label = info.language if language == "auto" else language
    return text, label, float(info.language_probability)


# --------------------------------------------------------------------- remote
def _wav_bytes(audio: np.ndarray) -> bytes:
    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def _groq_request(wav: bytes, lang, prompt, retry: bool) -> dict:
    import httpx

    data = {"model": GROQ_MODEL, "response_format": "verbose_json", "temperature": "0"}
    if lang:
        data["language"] = lang
    if prompt:
        data["prompt"] = prompt
    headers = {"Authorization": f"Bearer {GROQ_API_KEY}"}
    for attempt in range(2):
        resp = httpx.post(
            GROQ_URL, headers=headers, data=data,
            files={"file": ("audio.wav", wav, "audio/wav")}, timeout=30,
        )
        if resp.status_code == 429 and attempt == 0 and retry:  # rate limited: wait once
            try:
                wait = float(resp.headers.get("retry-after", "2"))
            except ValueError:
                wait = 2.0
            time.sleep(min(wait, 5.0))
            continue
        resp.raise_for_status()
        return resp.json()
    raise RuntimeError("Groq request failed")  # pragma: no cover


def _transcribe_groq(audio, language, final):
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is not set")
    wav = _wav_bytes(audio)
    lang, prompt = _language_args(language)
    res = _groq_request(wav, lang, prompt, retry=final)
    label = language
    if language == "auto":
        name = str(res.get("language", "")).lower()
        label = _NAME_TO_CODE.get(name, name[:2])
        if label not in AUTO_LANGUAGES:
            if not final:
                return "", label, 0.0  # drop doubtful interim text
            # Mis-detected (e.g. Urdu for Hinglish): redo it as Hindi.
            res = _groq_request(wav, "hi", PROMPTS["hi"], retry=True)
            label = "hi"
    return (res.get("text") or "").strip(), label, 1.0
