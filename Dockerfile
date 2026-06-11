# ==========================================
# STAGE 1: BUILD ENVIRONMENT
# ==========================================
FROM python:3.11-slim AS builder

WORKDIR /app

# Install native compilation build dependencies if packages require C-extensions
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Force pip to isolate cache targets
COPY requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# ==========================================
# STAGE 2: RUNTIME RUNNER ENVIRONMENT
# ==========================================
FROM python:3.11-slim AS runner

WORKDIR /app

# Secure execution: Add a non-privileged system user to run the server container
RUN groupadd -g 999 appuser && useradd -r -u 999 -g appuser appuser

# Copy installed dependencies and application code
COPY --from=builder /root/.local /home/appuser/.local
COPY --chown=appuser:appuser src/ ./src/
COPY --chown=appuser:appuser app_dashboard.py .

# This pulls the pre-built local database folder straight into your container root
COPY --chown=appuser:appuser production_faiss_index/ ./production_faiss_index/

# Expose Streamlit's default production engine network interface port
EXPOSE 8501

ENV PATH=/home/appuser/.local/bin:$PATH
ENV PYTHONUNBUFFERED=1

USER appuser

# Healthcheck parameters ensure cloud load-balancers flag dead container drops instantly
HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
  CMD curl --fail http://localhost:8501/_stcore/health || exit 1

ENTRYPOINT ["streamlit", "run", "app_dashboard.py", "--server.port=8501", "--server.address=0.0.0.0"]