# CPU audio service: speech detection + speaker identification (see main.py)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libsndfile1 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN python -m pip install -r requirements.txt

COPY main.py ./

# Download the voice model while building, so the container starts without internet
RUN python -c "import main; main.Models()" \
    && useradd --create-home --uid 10001 appuser \
    && chown -R appuser:appuser /models
ENV HF_HUB_OFFLINE=1
USER appuser

EXPOSE 8001
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8001", "--workers", "1"]
