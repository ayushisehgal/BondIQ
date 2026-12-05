FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/backend

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system bondiq \
    && useradd --system --gid bondiq --home-dir /app --shell /sbin/nologin bondiq

COPY requirements.txt ./requirements.txt
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY backend ./backend
COPY scripts ./scripts
COPY data ./data
COPY artifacts ./artifacts

RUN mkdir -p /app/artifacts/models /app/artifacts/uncertainty /app/data/synthetic /app/data/processed /app/data/raw \
    && chown -R bondiq:bondiq /app

USER bondiq

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=120s --retries=5 \
    CMD curl -fsS http://127.0.0.1:8000/api/v1/ready || exit 1

CMD ["sh", "-c", "python scripts/bootstrap_demo.py && uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port 8000"]
