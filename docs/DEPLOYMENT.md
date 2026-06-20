# CivicAssist Deployment Guide

## Docker Deployment (Recommended for Production)

```bash
# 1. Clone and configure
git clone https://github.com/YOUR_USERNAME/civicassist.git
cd civicassist
cp .env.example .env
# Edit .env with ANTHROPIC_API_KEY

# 2. Add policy PDFs
mkdir -p data/documents
# Copy your 500+ municipal PDFs into data/documents/

# 3. Build and start
 cd docker
docker-compose up -d

# 4. Ingest documents
docker-compose exec civicassist python scripts/ingest_documents.py
```

## Render Deployment

1. Push to GitHub
2. New Web Service → Connect repo
3. Build: `pip install -r requirements.txt`
4. Start: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
5. Add `ANTHROPIC_API_KEY` env var
6. Mount disk for `data/` directory persistence

## Local Development

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python scripts/ingest_documents.py
uvicorn app.main:app --reload
```

## Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `ANTHROPIC_API_KEY` | Yes | Claude API key |
| `APP_ENV` | No | `development` or `production` |
| `VECTOR_STORE_PATH` | No | Path to FAISS index |
| `DOCUMENTS_PATH` | No | Path to PDF documents |
| `EMBEDDING_MODEL` | No | Sentence-transformers model |
| `CHUNK_SIZE` | No | Text chunk size (default: 1000) |
| `TOP_K_RETRIEVAL` | No | Number of chunks to retrieve (default: 8) |
