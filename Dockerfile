FROM python:3.12-slim as builder

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

RUN pip install --no-cache-dir --user -r requirements.txt


FROM python:3.12-slim

WORKDIR /app

COPY --from=builder /root/.local /root/.local

ENV PATH=/root/.local/bin:$PATH

COPY main.py .
COPY src/ ./src/

ARG HF_TOKEN
ARG HF_REPO_NAME=phuhuyqhqb/phobert-sentiment-vi

ENV HF_TOKEN=${HF_TOKEN}
ENV HF_REPO_NAME=${HF_REPO_NAME}
ENV PYTHONUNBUFFERED=1

RUN mkdir -p phobert-sentiment-model

RUN if [ -n "$HF_TOKEN" ]; then \
    echo "📥 Downloading model from HuggingFace..."; \
    python -c "from src.model_registry import ModelRegistry; \
    import os; \
    registry = ModelRegistry(); \
    registry.download_from_huggingface( \
    repo_name=os.getenv('HF_REPO_NAME'), \
    output_path='./phobert-sentiment-model', \
    token=os.getenv('HF_TOKEN') \
    )"; \
    echo "✅ Model downloaded"; \
    else \
    echo "⚠️ HF_TOKEN not provided, model will be downloaded at runtime"; \
    fi

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD python -c "import requests; requests.get('http://localhost:8000/health', timeout=5)" || exit 1

CMD ["python", "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]