FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DATA_DIR=/var/data

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt \
    # bake the Copilot runtime into the image instead of downloading it on the first AI request
    && python -m copilot download-runtime --in-process

COPY app ./app

EXPOSE 10000
# One worker: scan progress and the live-quote cache live in this process; data is on the attached disk.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-10000} --workers 1"]
