# Usage Guide

## Installation

```bash
git clone <repo>
cd thoth
make install
cp .env.example .env
# Edit .env with your OpenAI API key
```

## Starting Services

```bash
# Start Elasticsearch
make es-up

# Start API server
make run-api
```

## CLI Commands

### `thoth ingest <source>`

Ingest a document into the search index. Supports:
- Text files (`.txt`, `.md`)
- PDFs (`.pdf`)
- Web pages (URL starting with `http://` or `https://`)
- Code files (`.py`, `.js`, `.ts`, `.rs`, `.go`, `.java`, `.cpp`)

```bash
thoth ingest data/demo/introduction.md
thoth ingest https://example.com/page
thoth ingest path/to/file.pdf
```

### `thoth search <query>`

Search the index and display results.

```bash
thoth search "What is RAG?" --top-k 5
thoth search "hybrid search" --top-k 3 --no-rerank
thoth search "elasticsearch vector" --json-output
```

### `thoth evaluate <dataset>`

Run search quality evaluation.

```bash
thoth evaluate data/sample_queries.jsonl
thoth evaluate data/sample_queries.jsonl --compare
thoth evaluate data/sample_queries.jsonl --compare -o report.md
```

### `thoth index`

Manage search indices.

```bash
thoth index list
thoth index recreate
```

## API Endpoints

### `POST /api/search`

```json
{
  "query": "What is hybrid search?",
  "top_k": 10,
  "rerank_top_k": 50,
  "fusion_k": 60,
  "use_reranker": true
}
```

### `POST /api/rag`

Same body as search but returns a generated answer with citations.

### `POST /api/documents/ingest?source=<path>`

Ingest a document by path or URL.

### `DELETE /api/documents/{doc_id}`

Delete a document by ID.

### `POST /api/index/create`

Recreate the search index (deletes all documents).

## Evaluation Metrics

| Metric | Description | Range |
|--------|-------------|-------|
| nDCG@10 | Normalized Discounted Cumulative Gain at rank 10 | 0.0–1.0 |
| MRR | Mean Reciprocal Rank | 0.0–1.0 |
| Precision@10 | Precision at rank 10 | 0.0–1.0 |
