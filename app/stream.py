"""Per-connection streaming logic: energy VAD + rolling utterance transcription.

Protocol (client -> server)
  binary frame : raw little-endian int16 PCM, mono, 16 kHz
  text frame   : {"type":"config","language":"auto|hi|en|hinglish"}
                 {"type":"flush"}   finalize whatever is buffered, then reply "flushed"

Protocol (server -> client)
  {"type":"ready","model_ready":bool}
  {"type":"partial","text":...,"language":...}   interim text for the current utterance
  {"type":"final","text":...,"language":...}     committed utterance
  {"type":"clear"}                               discard the interim text (noise / empty)
  {"type":"flushed"}
"""
import asyncio
import os

import numpy as np

from . import stt

SR = 16000
SILENCE_END = 0.8      # seconds of silence that close an utterance
MAX_UTTERANCE = 25.0   # hard cap so a long monologue is still committed in pieces
# Seconds of new audio between interim results. The remote API has a free-tier
# rate limit (20 requests/min), so interim results are less frequent there.
PARTIAL_EVERY = float(os.getenv("PARTIAL_EVERY", "4.0" if stt.BACKEND == "groq" else "1.0"))
MIN_SPEECH = 0.25      # ignore blips shorter than this
BASE_THRESHOLD = 0.012


class StreamSession:
    def __init__(self, ws):
        self.ws = ws
        self.language = "auto"
        self.uid = 0
        self.floor = 0.004  # running estimate of background noise
        self.partial_task: asyncio.Task | None = None
        self._reset()

    def _reset(self):
        self.chunks: list[np.ndarray] = []
        self.preroll: list[np.ndarray] = []
        self.started = False
        self.silence = 0.0
        self.speech = 0.0
        self.samples = 0
        self.last_partial = 0.0

    async def send(self, obj: dict):
        try:
            await self.ws.send_json(obj)
        except Exception:
            pass

    async def _run(self, audio: np.ndarray, final: bool):
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            stt.EXECUTOR, stt.transcribe, audio, self.language, final
        )

    async def control(self, msg: dict):
        kind = msg.get("type")
        if kind == "config":
            lang = str(msg.get("language", "auto"))
            self.language = lang if lang in {"auto", "hi", "en", "kn", "hinglish", "kanglish"} else "auto"
        elif kind == "flush":
            await self.finalize()
            await self.send({"type": "flushed"})

    async def feed(self, pcm: bytes):
        if len(pcm) < 2:
            return
        x = np.frombuffer(pcm[: len(pcm) // 2 * 2], dtype=np.int16).astype(np.float32) / 32768.0
        dur = len(x) / SR
        rms = float(np.sqrt(np.mean(x * x)))
        is_speech = rms > max(BASE_THRESHOLD, self.floor * 3)

        if not is_speech and not self.started:
            self.floor = 0.95 * self.floor + 0.05 * rms  # adapt to room noise

        if is_speech:
            if not self.started:
                self.started = True
                self.chunks = list(self.preroll)  # keep a little lead-in audio
                self.samples = sum(len(c) for c in self.chunks)
            self.silence = 0.0
            self.speech += dur
        elif self.started:
            self.silence += dur

        if self.started:
            self.chunks.append(x)
            self.samples += len(x)
        else:
            self.preroll = (self.preroll + [x])[-2:]
            return

        secs = self.samples / SR
        if self.silence >= SILENCE_END or secs >= MAX_UTTERANCE:
            await self.finalize()
        elif (
            secs - self.last_partial >= PARTIAL_EVERY
            and self.speech >= MIN_SPEECH
            and (self.partial_task is None or self.partial_task.done())
        ):
            self.last_partial = secs
            audio = np.concatenate(self.chunks)
            self.partial_task = asyncio.create_task(self._partial(audio, self.uid))

    async def _partial(self, audio: np.ndarray, uid: int):
        try:
            text, lang, _ = await self._run(audio, final=False)
        except Exception:
            return  # interim results are best-effort (e.g. rate-limited): skip silently
        if uid == self.uid and text:  # drop stale results from finished utterances
            await self.send({"type": "partial", "text": text, "language": lang})

    async def finalize(self):
        if not self.chunks:
            self._reset()
            return
        audio = np.concatenate(self.chunks)
        speech = self.speech
        self.uid += 1  # invalidates any in-flight partial
        self._reset()
        if speech < MIN_SPEECH:
            await self.send({"type": "clear"})
            return
        try:
            text, lang, _ = await self._run(audio, final=True)
        except Exception as exc:
            await self.send({"type": "error", "message": str(exc)})
            return
        if text:
            await self.send({"type": "final", "text": text, "language": lang})
        else:
            await self.send({"type": "clear"})
