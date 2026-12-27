# Multi-stage Dockerfile for Medical Prediction System
# CPU-only production build (GPU stages removed for simplicity)

# Build argument to force cache invalidation
ARG CACHE_BUST=5

# =====================================================================
# Base stage - common dependencies
# =====================================================================
FROM python:3.11-slim as base

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLCONFIGDIR=/tmp/matplotlib

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    git \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgl1 \
    libgomp1 \
    wget \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user
RUN groupadd -r appuser && useradd -r -g appuser appuser

# Set working directory
WORKDIR /app

# =====================================================================
# Builder stage - install Python dependencies
# =====================================================================
FROM base as builder

# Copy dependency files
COPY pyproject.toml requirements.txt requirements-dev.txt ./

# Install Python dependencies
RUN pip install --upgrade pip setuptools wheel && \
    pip install --no-cache-dir -r requirements.txt

# =====================================================================
# Development stage (build with: docker build --target development)
# =====================================================================
FROM base as development

# Install dev dependencies
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

COPY --chown=appuser:appuser src/ ./src/
COPY --chown=appuser:appuser configs/ ./configs/
COPY --chown=appuser:appuser pyproject.toml ./
COPY --chown=appuser:appuser requirements.txt ./
COPY --chown=appuser:appuser requirements-dev.txt ./

RUN pip install --no-cache-dir -r requirements-dev.txt && \
    pip install --no-cache-dir -e .

RUN mkdir -p /app/models /app/logs /app/data && \
    chown -R appuser:appuser /app/models /app/logs /app/data

USER appuser

EXPOSE 8000 8501

CMD ["bash"]

# =====================================================================
# Production stage - minimal runtime (DEFAULT TARGET)
# =====================================================================
FROM base as production

# Copy installed packages from builder
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Copy application code (source goes to /app/src for setuptools find)
COPY --chown=appuser:appuser src/ ./src/
COPY --chown=appuser:appuser configs/ ./configs/
COPY --chown=appuser:appuser pyproject.toml ./
COPY --chown=appuser:appuser README.md ./

# Install package (NOT editable - more reliable in containers)
RUN pip install --no-cache-dir .

# Create directories for models and logs
RUN mkdir -p /app/models /app/logs /app/data && \
    chown -R appuser:appuser /app/models /app/logs /app/data

# Download trained model weights at build time.
# Upload models/chest_xray/densenet121/epoch=000-val_f1_macro=0.2104.ckpt
# (86 MB, produced by scripts/generate_synthetic_data.py + trainer) to a public
# file host (e.g. a GitHub Release asset) and paste the direct download URL
# below. If left as the placeholder, the API starts with random weights.
RUN mkdir -p /app/models/chest_xray/densenet121 && \
    (wget -q --tries=2 --connect-timeout=20 \
      "https://github.com/yuvan05-ship-it/medical-prediction-system/releases/download/v1.0-weights/epoch=000-val_f1_macro=0.2104.ckpt" \
      -O /tmp/model.ckpt.part && \
      mv /tmp/model.ckpt.part /app/models/chest_xray/densenet121/epoch=000-val_f1_macro=0.2104.ckpt \
     || echo "Model weights URL not configured - API will use random weights")

# Switch to non-root user
USER appuser

# Expose ports
EXPOSE 8000 8501

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Default command - API server (uses PORT env var from Render/Cloud Run)
CMD ["sh", "-c", "python -m uvicorn medical_prediction_system.api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]