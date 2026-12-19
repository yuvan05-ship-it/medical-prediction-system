# Multi-stage Dockerfile for Medical Prediction System
# Supports both CPU and GPU builds

# =====================================================================
# Base stage - common dependencies
# =====================================================================
FROM python:3.11-slim as base

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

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
# GPU stage - with CUDA support (optional)
# =====================================================================
FROM nvidia/cuda:12.2-runtime-ubuntu22.04 as gpu-base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 \
    python3.11-venv \
    python3-pip \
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

RUN ln -s /usr/bin/python3.11 /usr/bin/python

RUN groupadd -r appuser && useradd -r -g appuser appuser

WORKDIR /app

COPY pyproject.toml requirements.txt requirements-dev.txt ./

RUN pip install --upgrade pip setuptools wheel && \
    pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cu121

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

# Copy application code
COPY --chown=appuser:appuser src/ ./src/
COPY --chown=appuser:appuser configs/ ./configs/
COPY --chown=appuser:appuser pyproject.toml ./

# Install package in development mode
RUN pip install --no-cache-dir -e .

# Create directories for models and logs
RUN mkdir -p /app/models /app/logs /app/data && \
    chown -R appuser:appuser /app/models /app/logs /app/data

# Switch to non-root user
USER appuser

# Expose ports
EXPOSE 8000 8501

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Default command - API server
CMD ["python", "-m", "uvicorn", "medical_prediction_system.api.main:app", "--host", "0.0.0.0", "--port", "8000"]


# =====================================================================
# GPU Production stage
# =====================================================================
FROM gpu-base as gpu-production

COPY --from=gpu-base /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=gpu-base /usr/local/bin /usr/local/bin

COPY --chown=appuser:appuser src/ ./src/
COPY --chown=appuser:appuser configs/ ./configs/
COPY --chown=appuser:appuser pyproject.toml ./

RUN pip install --no-cache-dir -e .

RUN mkdir -p /app/models /app/logs /app/data && \
    chown -R appuser:appuser /app/models /app/logs /app/data

USER appuser

EXPOSE 8000 8501

HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["python", "-m", "uvicorn", "medical_prediction_system.api.main:app", "--host", "0.0.0.0", "--port", "8000"]