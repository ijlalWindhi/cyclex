FROM python:3.13-slim

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TZ=Asia/Jakarta

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
        tzdata \
        tesseract-ocr tesseract-ocr-eng tesseract-ocr-ind \
        libgl1 libglib2.0-0 libsm6 libxrender1 libxext6 \
        build-essential gcc \
    && ln -snf /usr/share/zoneinfo/$TZ /etc/localtime \
    && echo $TZ > /etc/timezone \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --upgrade pip && pip install --no-cache-dir -r /app/requirements.txt

COPY app /app/app

EXPOSE 8000
