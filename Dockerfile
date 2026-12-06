FROM --platform=$BUILDPLATFORM node:22-bookworm-slim AS frontend
WORKDIR /ui
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.11-slim-bookworm
WORKDIR /app
ENV PYTHONUNBUFFERED=1 TRAFFIC_DB_PATH=/data/traffic.sqlite3
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY backend/requirements.txt backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt
COPY backend/main.py backend/check.py backend/traffic_analysis.py backend/
COPY backend/models/indotraffic_yolo26n.onnx backend/models/
COPY --from=frontend /ui/dist frontend/dist
RUN python -m backend.check && python -c "from backend.main import MODEL_PATH, ort; ort.InferenceSession(str(MODEL_PATH), providers=['CPUExecutionProvider'])"
RUN useradd --system --uid 10001 arus && install -d -o arus /data
USER arus
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
