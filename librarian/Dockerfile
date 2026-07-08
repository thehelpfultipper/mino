# Stage 1: build dependencies
FROM python:3.11-slim AS builder
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# Stage 2: the actual runtime image
FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/*
RUN useradd --create-home librarian
WORKDIR /app
COPY --from=builder /root/.local /home/librarian/.local
COPY src/ ./src/
USER librarian
ENV PATH=/home/librarian/.local/bin:$PATH

CMD ["python", "src/ingest.py"]