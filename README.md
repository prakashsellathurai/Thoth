# Thoth

> Demo vibe coded + Learning project to learn search relevancy

Hybrid search engine combining **BM25 + vector search** (Elasticsearch dense_vector), reranked with **CrossEncoder**, and integrated with **GPT-4o** for RAG. Evaluated with **nDCG, MRR, and Precision@k**.

## Architecture

```
Documents → Loaders → Chunkers → Embedder → Elasticsearch (BM25 + dense_vector)
                                                         ↓
User Query → Hybrid Search (RRF fusion) → CrossEncoder Rerank → LLM (RAG)
                                                         ↓
                                              Evaluation (nDCG, MRR, P@k)
```

## Quick Start

### Prerequisites

- Python 3.11+
- Docker & Docker Compose (for Elasticsearch)
- OpenAI API key

### Setup

```bash
# Install dependencies
make install

# Copy and edit environment
cp .env.example .env
# Set OPENAI_API_KEY in .env

# Start Elasticsearch
make es-up

# Run the demo
./scripts/demo.sh
```

### CLI Usage

```bash
# Ingest a document
thoth ingest data/demo/introduction.md

# Search
thoth search "What is RAG?" --top-k 5

# Run evaluation
thoth evaluate data/sample_queries.jsonl --compare

# Manage index
thoth index recreate
```

### API

```bash
# Start the API server
make run-api

# Search
curl -X POST http://localhost:8000/api/search \
  -H "Content-Type: application/json" \
  -d '{"query": "What is hybrid search?", "top_k": 5}'

# RAG
curl -X POST http://localhost:8000/api/rag \
  -H "Content-Type: application/json" \
  -d '{"query": "Explain nDCG metrics", "top_k": 3}'

# Ingest
curl -X POST "http://localhost:8000/api/documents/ingest?source=./data/demo/introduction.md"
```

## Project Structure

```
src/thoth/
├── api/           # FastAPI routes
├── cli/           # Click CLI commands
├── evaluation/    # nDCG, MRR, Precision@k
├── ingestion/     # Loaders, chunkers, embedders, indexer
├── rag/           # GPT-4o RAG integration
├── search/        # Hybrid search, fusion, reranker
└── models.py      # Pydantic models
```

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Full-text search | Elasticsearch BM25 |
| Vector search | Elasticsearch dense_vector (HNSW) |
| Embeddings | OpenAI text-embedding-3-small |
| Reranking | CrossEncoder (ms-marco-MiniLM-L6-v2) |
| LLM | OpenAI GPT-4o |
| API | FastAPI |
| CLI | Click |
| Dependencies | Poetry |
