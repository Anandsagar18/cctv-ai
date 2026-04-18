# ── Stage 1: builder ──────────────────────────────────────────────────────────
# Install Python deps into a clean layer so the final image stays small.
FROM python:3.10-slim AS builder

WORKDIR /build
COPY requirements.txt .

RUN pip install --upgrade pip && \
    pip install --no-cache-dir --prefix=/install -r requirements.txt


# ── Stage 2: runtime ──────────────────────────────────────────────────────────
# CUDA base for GPU inference. CPU-only deployments: swap to python:3.10-slim.
# For DigitalOcean GPU droplet: use nvidia/cuda:12.1.0-cudnn8-runtime-ubuntu22.04
FROM python:3.10-slim AS runtime

# Install OpenCV system dependencies (needed by opencv-python-headless)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Copy installed packages from builder
COPY --from=builder /install /usr/local

WORKDIR /app
COPY . .

# Create required directories (volumes will mount over these in production)
RUN mkdir -p storage/events/snapshots storage/events/clips logs

# Non-root user for security
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

# ── Environment defaults (override in docker-compose or cloud env) ────────────
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    OUTPUT_DIR=storage/events \
    API_HOST=0.0.0.0 \
    API_PORT=8000

EXPOSE 8000

# Default: run the API. Pipeline runs as a separate service (see docker-compose).
CMD ["python", "-m", "uvicorn", "api.main:create_app", "--factory", \
     "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
