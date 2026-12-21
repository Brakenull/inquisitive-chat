# One image for both Railway services:
#   daily job (cron):  default CMD, runs once and exits
#   chat web:          start command  /bin/sh -c "exec uvicorn app:app --host 0.0.0.0 --port $PORT"
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY *.py ./
COPY static/ static/

RUN useradd --create-home --uid 10001 app
USER app

CMD ["python", "main.py"]
