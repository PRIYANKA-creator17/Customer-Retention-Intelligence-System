# =============================================================================
# Production Dockerfile — multi-stage build
# =============================================================================
# Stage 1: Build dependencies (heavy, cached layer)
# Stage 2: Runtime image (slim, no build tools)
# =============================================================================

# ---------- Stage 1: builder ----------
FROM python:3.11-slim AS builder

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

# ---------- Stage 2: runtime ----------
FROM python:3.11-slim AS runtime

WORKDIR /app

# Copy installed packages from builder
COPY --from=builder /install /usr/local

# Copy project source
COPY config/ config/
COPY src/ src/
COPY scripts/ scripts/
COPY .streamlit/ .streamlit/

# Create data and log directories
RUN mkdir -p data/raw data/processed data/models data/outputs logs

# Non-root user for security
RUN useradd --create-home appuser && chown -R appuser:appuser /app
USER appuser

# Default: start the API server
EXPOSE 8000
CMD ["python", "scripts/serve_api.py"]
