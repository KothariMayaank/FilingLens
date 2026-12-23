FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FASTEMBED_CACHE_PATH=/models

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY filinglens ./filinglens
COPY config ./config
COPY data/demo ./data/demo

RUN useradd --create-home app && mkdir -p /models /app/index && chown -R app /models /app/index
USER app

EXPOSE 8000
CMD ["sh", "-c", "uvicorn filinglens.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
