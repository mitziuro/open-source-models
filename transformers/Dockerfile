# syntax=docker/dockerfile:1
# Runs the original Hugging Face files (huggingface/<org>/<model>) with PyTorch on CPU,
# behind the same API as serving/. Build from the repository root:
#   docker build -t transformers-model-server -f transformers/Dockerfile transformers
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    HF_HOME=/tmp/hf TOKENIZERS_PARALLELISM=false
WORKDIR /app
COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 \
 && pip install -r requirements.txt
COPY server.py .
USER 1000:1000
EXPOSE 8080
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1", "--no-access-log"]
