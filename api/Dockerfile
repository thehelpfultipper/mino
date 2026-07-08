# Stage 1: build dependencies
FROM python:3.11-slim AS builder
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# Stage 2: the actual runtime image
FROM python:3.11-slim
RUN useradd --create-home apiuser
WORKDIR /app
COPY --from=builder /root/.local /home/apiuser/.local
COPY src/ ./src/
COPY static/ ./static/
USER apiuser
ENV PATH=/home/apiuser/.local/bin:$PATH
CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000", "--timeout-keep-alive", "300"]