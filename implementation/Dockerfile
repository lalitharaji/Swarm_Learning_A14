FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# libgomp1 is required by PyTorch on slim base images
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY peer/ ./peer/
COPY models/ ./models/
COPY config/ ./config/
COPY data/ ./data/
COPY communication/ ./communication/
COPY aggregation/ ./aggregation/

EXPOSE 8000

CMD ["uvicorn", "peer.main:app", "--host", "0.0.0.0", "--port", "8000"]
