FROM python:3.12-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false INDEX_BACKEND=postgres
WORKDIR /service
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libicu72 libxml2 libxslt1.1 libldap-2.5-0 libzstd1 liblz4-1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt requirements-postgres.txt ./
RUN pip install --no-cache-dir -r requirements-postgres.txt
COPY scripts/download_models.py scripts/download_models.py
RUN python scripts/download_models.py
COPY app/ app/
COPY data/articles.json data/index.npz data/
COPY evaluation/*results.json evaluation/
RUN useradd -m -u 10001 demo
USER demo
EXPOSE 8000
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1 --no-access-log"]
