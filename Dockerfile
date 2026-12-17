# syntax=docker/dockerfile:1.7

FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    git \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml requirements.txt ./
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY configs ./configs
COPY data ./data
COPY scripts ./scripts
COPY src ./src
COPY web ./web
COPY README.md ./

RUN pip install --no-deps -e .

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8000/api/health || exit 1

CMD ["uvicorn", "modelweaver.api.server:app", "--host", "0.0.0.0", "--port", "8000"]


FROM base AS cpu
ENV MODELWEAVER_MODE=demo


FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04 AS cuda

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODELWEAVER_MODE=live \
    MODELWEAVER_VRAM_BUDGET_MB=8192

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 \
    python3.11-venv \
    python3-pip \
    curl \
    git \
    ffmpeg \
    && ln -sf /usr/bin/python3.11 /usr/bin/python \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml requirements.txt ./
RUN python -m pip install --upgrade pip \
    && python -m pip install -r requirements.txt \
    && python -m pip install ".[train,multimodal]"

COPY configs ./configs
COPY data ./data
COPY scripts ./scripts
COPY src ./src
COPY web ./web
COPY README.md ./

RUN python -m pip install --no-deps -e .

EXPOSE 8000

CMD ["uvicorn", "modelweaver.api.server:app", "--host", "0.0.0.0", "--port", "8000"]
