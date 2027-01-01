FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    SENTINEL_ORT_THREADS=4 \
    SENTINEL_ONNX_PATH=/app/artifacts/phase3/extractor_int8.onnx \
    SENTINEL_MODELS_DIR=/app/artifacts/phase2/models

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml requirements-serve.txt README.md ./
COPY src/ ./src/

RUN pip install --no-cache-dir --upgrade "setuptools>=68.0" wheel && \
    pip install --no-cache-dir -r requirements-serve.txt && \
    pip install --no-cache-dir --no-build-isolation --no-deps . && \
    python -c "import importlib.util; assert importlib.util.find_spec('torch') is None"

EXPOSE 8000

CMD ["uvicorn", "sentinel.serve.app:app", "--host", "0.0.0.0", "--port", "8000"]
