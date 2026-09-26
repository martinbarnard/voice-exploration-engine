# breeze2 — Breeze TTS 2 voice generation image.
# The torch cu128 wheels bundle the CUDA runtime; the host just needs the
# NVIDIA driver + nvidia-container-toolkit.
#
#   docker compose up -d --build                        # HTTP server on :8000 (default)
#   ./docker-voicegen.sh --description ... --text ...   # one-shot CLI run
FROM python:3.12-slim

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DEFAULT_TIMEOUT=600 \
    PYTHONUNBUFFERED=1 \
    BREEZE2_MODEL_DIR=/models \
    HOME=/tmp

WORKDIR /app

RUN pip install torch==2.9.1 torchaudio==2.9.1 --index-url https://download.pytorch.org/whl/cu128
COPY requirements.txt .
RUN pip install -r requirements.txt

# Triton (used by comfy-kitchen's INT8 kernels) JIT-compiles a small C helper at runtime.
# curl is for the healthcheck.
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev curl \
    && rm -rf /var/lib/apt/lists/*

# Less fragmentation on long generations (set late to keep the torch layer cached).
ENV PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

COPY voicegen.py ./
COPY breeze2/ ./breeze2/

VOLUME ["/models", "/out"]
EXPOSE 8000
WORKDIR /out
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
    CMD curl -sf http://localhost:8000/health || exit 1
CMD ["uvicorn", "--app-dir", "/app", "breeze2.server:app", "--host", "0.0.0.0", "--port", "8000"]
