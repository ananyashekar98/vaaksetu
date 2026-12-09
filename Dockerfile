FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/huggingface \
    PORT=7860
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app app
COPY frontend frontend

# STT_BACKEND=local bakes the Whisper model into the image so the first request
# isn't a cold download. STT_BACKEND=groq (hosted Whisper) needs no model at all.
ARG STT_BACKEND=local
ARG WHISPER_MODEL=small
ENV STT_BACKEND=${STT_BACKEND} WHISPER_MODEL=${WHISPER_MODEL}
RUN if [ "$STT_BACKEND" = "local" ]; then \
      python -c "from faster_whisper import WhisperModel; WhisperModel('${WHISPER_MODEL}', device='cpu', compute_type='int8')"; \
    fi

# Hugging Face Spaces runs containers as uid 1000.
RUN useradd -m -u 1000 user && mkdir -p /app/data && chown -R user /app
USER user

EXPOSE 7860
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
