
"""
Speech-to-text engine: faster-whisper (open source, self-hosted, CPU friendly).

The model is loaded lazily (or preloaded in a background thread at startup) so
importing this module is cheap and tests don't need the model weights.
"""
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

MODEL_NAME = os.getenv("WHISPER_MODEL", "small")
DEVICE = os.getenv("WHISPER_DEVICE", "cpu")
COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE", "int8")

# One worker => the model is never used from two threads at once, and partial /
# final requests are naturally queued in order.
EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="whisper")

_model = None
_lock = threading.Lock()

# Whisper mimics the script of its prompt, so a Roman-script Hinglish prompt
# nudges it to write Hindi speech in Roman letters ("Hinglish") instead of Devanagari.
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


def is_ready() -> bool:
    return _model is not None


def preload() -> None:
    try:
        get_model()
    except Exception as exc:  # pragma: no cover - best effort warm-up
        print(f"[stt] model preload failed: {exc}")


def transcribe(audio: np.ndarray, language: str = "auto", final: bool = True):
    """Transcribe 16 kHz mono float32 audio.

    Returns (text, language_label, confidence). `final=False` uses greedy
    decoding for low-latency interim results; `final=True` uses beam search.
    """
    model = get_model()
    kwargs = dict(
        beam_size=5 if final else 1,
        temperature=0.0,
        condition_on_previous_text=False,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 400},
        no_speech_threshold=0.6,
    )
    label = language
    if language in ROMAN_MODES:
        kwargs.update(language=ROMAN_MODES[language], initial_prompt=PROMPTS[language])
    elif language in ("hi", "kn"):
        kwargs.update(language=language, initial_prompt=PROMPTS[language])
    elif language != "auto":
        kwargs.update(language=language)
    else:
        picked = _pick_language(model, audio)
        if picked:
            kwargs.update(language=picked)

    segments, info = model.transcribe(audio, **kwargs)
    text = " ".join(s.text.strip() for s in segments).strip()

    if language == "auto":
        label = info.language
    if len(audio) / 16000 < 2.5 and text.lower().strip(" .!?,") in _HALLUCINATIONS:
        text = ""
    return text, label, float(info.language_probability)
