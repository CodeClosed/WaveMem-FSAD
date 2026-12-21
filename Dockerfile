# Stage 1: Build React workbench frontend
FROM node:22-slim AS frontend-builder
WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# Stage 2: FastAPI + CPU PyTorch runtime serving SPA + /api + /assets
FROM python:3.12-slim
WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src:/app \
    HF_HOME=/app/.cache/huggingface \
    TORCH_HOME=/app/.cache/torch \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates tar && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch wheels first to keep image compact
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    "torch>=2.2.0" "torchvision>=0.17.0"

# Install runtime dependencies
RUN pip install --no-cache-dir \
    "timm>=1.0.0" \
    "numpy>=1.26.0" \
    "pandas>=2.2.0" \
    "scipy>=1.12.0" \
    "scikit-learn>=1.4.0" \
    "pyyaml>=6.0.1" \
    "matplotlib>=3.8.0" \
    "pillow>=10.2.0" \
    "fastapi>=0.115.0" \
    "uvicorn[standard]>=0.32.0" \
    "python-multipart>=0.0.12"

# Copy application code and built frontend
COPY pyproject.toml ./
COPY configs/ ./configs/
COPY src/ ./src/
COPY api/ ./api/
COPY --from=frontend-builder /frontend/dist ./frontend/dist

# Fetch verified v3 checkpoints, benchmark CSVs, pre-rendered strips, and sample tray images
ARG ASSETS_URL=https://github.com/CodeClosed/WaveMem-FSAD/releases/download/v3-demo-assets/wavemem-v3-demo-assets.tar.gz
RUN curl -fsSL "$ASSETS_URL" | tar -xz -C /app

# Pre-cache DINOv2 ViT-S/14 weights for fast cold starts
RUN python -c "import timm; timm.create_model('vit_small_patch14_dinov2.lvd142m', pretrained=True)"

# Disable runtime Hugging Face network checks, cap cache for 1 GB RAM, and warm default sample
ENV HF_HUB_OFFLINE=1 \
    WAVEMEM_V3_CACHE_SIZE=2 \
    WAVEMEM_WARMUP=1

EXPOSE 8000
CMD ["sh", "-c", "exec uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
