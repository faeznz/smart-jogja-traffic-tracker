FROM --platform=$BUILDPLATFORM node:22-bookworm-slim AS frontend
WORKDIR /ui
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm test && npm run build

FROM python:3.11-slim-bookworm
ARG TARGETARCH
WORKDIR /app
ENV PYTHONUNBUFFERED=1 TRAFFIC_DB_PATH=/data/traffic.sqlite3
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY backend/requirements*.txt backend/
RUN if [ "$TARGETARCH" = "amd64" ]; then \
        pip install --no-cache-dir -r backend/requirements-nvidia.txt; \
    else \
        pip install --no-cache-dir -r backend/requirements.txt; \
    fi
COPY backend/main.py backend/check.py backend/storage.py backend/migrate_settings.py backend/system_resources.py backend/traffic_analysis.py backend/
COPY backend/models/indotraffic_yolo26s_960.onnx backend/models/
COPY --chmod=0644 backend/certs/arus-jogja-postgres.crt /run/secrets/postgres_ca
COPY --from=frontend /ui/dist frontend/dist
RUN python -m backend.check && \
    python -c "from backend.main import create_inference_session, validate_detector; validate_detector(create_inference_session())" && \
    if [ "$TARGETARCH" = "amd64" ]; then \
        python -c "from backend.main import ort; assert 'CUDAExecutionProvider' in ort.get_available_providers()"; \
    fi
RUN useradd --system --uid 10001 arus && install -d -o arus /data
USER arus
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
