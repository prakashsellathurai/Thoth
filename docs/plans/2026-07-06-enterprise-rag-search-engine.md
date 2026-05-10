# Enterprise RAG Search Engine Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build a hybrid search engine using BM25 + vector search (Elasticsearch dense_vector), reranked with CrossEncoder, and integrated with GPT-4o for RAG, with evaluation metrics (nDCG, MRR, Precision@10).

**Architecture:** Python monorepo. Documents ingested via pluggable loaders → chunked → embedded (OpenAI `text-embedding-3-small`) → indexed in Elasticsearch 8.x (BM25 text field + `dense_vector` field with HNSW). Search: hybrid fusion (RRF) → CrossEncoder reranking → GPT-4o RAG generation. Evaluation via custom toolkit over labeled Q&A pairs. FastAPI API layer.

**Tech Stack:** Python 3.11+, Elasticsearch 8.x, OpenAI API, sentence-transformers (CrossEncoder), FastAPI, Uvicorn, unstructured, pypdf, beautifulsoup4, tree-sitter (code parsing). Poetry for dependency management.

---

### Task 1: Project scaffolding & tooling

**Files:**
- Create: `pyproject.toml` (Poetry config with all deps)
- Create: `.gitignore`
- Create: `.env.example`
- Create: `Makefile` (common commands)
- Create: `src/thoth/__init__.py`
- Create: `docker-compose.yml` (Elasticsearch + app)
- Create: `Dockerfile`

**Steps:**
1. Write `pyproject.toml` with dependencies: `elasticsearch`, `openai`, `sentence-transformers`, `fastapi`, `uvicorn`, `pypdf`, `beautifulsoup4`, `unstructured`, `tree-sitter`, `pytest`, `pytest-asyncio`, `httpx`, `click`, `python-dotenv`, `tqdm`, `numpy`
2. Write `.gitignore` (Python, venvs, `.env`, `data/`, `*.parquet`)
3. Write `.env.example` with `OPENAI_API_KEY=`, `ES_URL=http://localhost:9200`
4. Write `Makefile` with targets: `install`, `lint`, `test`, `run-api`, `es-up`
5. Write `docker-compose.yml` with Elasticsearch 8.x (single node) service
6. Verify: `make install` creates venv and resolves deps

---

### Task 2: Document ingestion pipeline

**Files:**
- Create: `src/thoth/ingestion/__init__.py`
- Create: `src/thoth/ingestion/loaders.py` — BaseLoader, TextLoader, PDFLoader, WebLoader, CodeLoader
- Create: `src/thoth/ingestion/chunkers.py` — recursive character splitter, semantic chunker
- Create: `src/thoth/ingestion/embedders.py` — OpenAIEmbedder, SentenceTransformerEmbedder
- Create: `src/thoth/ingestion/indexer.py` — bulk index documents into ES
- Create: `src/thoth/ingestion/pipeline.py` — orchestrate load → chunk → embed → index
- Create: `tests/test_ingestion.py`
- Create: `scripts/ingest.py` — CLI entry point

**Key details:**
- `loaders.py`: each loader returns `List[Document(text, metadata)]`. PDF via `pypdf`, web via `beautifulsoup4`, code via `tree-sitter` (AST-aware chunking).
- `chunkers.py`: default chunk size 512 tokens with 128 overlap.
- `embedders.py`: `text-embedding-3-small` (1536-d), batching support.
- `indexer.py`: creates ES index with `dense_vector` (1536-d, HNSW) + `text` (BM25) + metadata fields.

---

### Task 3: Elasticsearch hybrid search

**Files:**
- Create: `src/thoth/search/__init__.py`
- Create: `src/thoth/search/client.py` — ES client wrapper
- Create: `src/thoth/search/hybrid.py` — hybrid query builder (BM25 + vector kNN)
- Create: `src/thoth/search/reranker.py` — CrossEncoder reranking
- Create: `src/thoth/search/fusion.py` — RRF score fusion
- Create: `src/thoth/models.py` — Pydantic models (SearchQuery, SearchResult, Document)
- Create: `tests/test_search.py`
- Create: `tests/test_reranker.py`

**Key details:**
- `hybrid.py`: executes both `match` query on `text` field and `knn` query on `dense_vector`, then fuses via RRF (`k=60`).
- `reranker.py`: uses `cross-encoder/ms-marco-MiniLM-L-6-v2` to rerank top-50 results down to top-10.
- `fusion.py`: `score = 1 / (k + rank_bm25) + 1 / (k + rank_vector)`.

---

### Task 4: RAG integration with GPT-4o

**Files:**
- Create: `src/thoth/rag/__init__.py` 
- Create: `src/thoth/rag/generator.py` — LLM wrapper for OpenAI
- Create: `src/thoth/rag/prompts.py` — prompt templates (system, context assembly, citation format)
- Create: `src/thoth/rag/context.py` — context window manager (token counting, truncation)
- Create: `tests/test_rag.py`

**Key details:**
- Context assembly: top-k documents → tokenization → truncate to fit model context window (128K for GPT-4o).
- Prompt includes: system instruction, retrieved chunks (with source attribution), user query.
- Returns: answer text + `cited_sources: List[str]`.

---

### Task 5: FastAPI API layer

**Files:**
- Create: `src/thoth/api/__init__.py`
- Create: `src/thoth/api/app.py` — FastAPI application
- Create: `src/thoth/api/routes/search.py` — `POST /search`, `POST /rag`
- Create: `src/thoth/api/routes/documents.py` — `POST /documents/ingest`, `DELETE /documents/{id}`
- Create: `src/thoth/main.py` — entry point (`uvicorn.run`)
- Create: `tests/test_api.py`

**Key details:**
- `POST /search`: query → hybrid search → rerank → return results
- `POST /rag`: query → hybrid search → rerank → context → LLM → return answer + citations
- `POST /documents/ingest`: accepts file upload or URL, runs ingestion pipeline
- Async endpoints using `httpx` for OpenAI calls.

---

### Task 6: Evaluation framework

**Files:**
- Create: `src/thoth/evaluation/__init__.py`
- Create: `src/thoth/evaluation/metrics.py` — nDCG, MRR, Precision@k implementations
- Create: `src/thoth/evaluation/dataset.py` — load labeled Q&A pairs from JSONL
- Create: `src/thoth/evaluation/evaluator.py` — run evaluation over full pipeline
- Create: `src/thoth/evaluation/report.py` — generate HTML/markdown report
- Create: `tests/test_metrics.py`
- Create: `scripts/evaluate.py` — CLI for evaluation runs
- Create: `data/sample_queries.jsonl` — sample evaluation set (10-20 queries with relevance judgments)

**Key details:**
- `nDCG@10`: Normalized Discounted Cumulative Gain at rank 10.
- `MRR`: Mean Reciprocal Rank (first relevant result).
- `Precision@10`: fraction of relevant in top 10.
- Evaluation runs compare: BM25-only vs vector-only vs hybrid vs hybrid+rerank.

---

### Task 7: CLI tools & scripting

**Files:**
- Create: `src/thoth/cli/__init__.py`
- Create: `src/thoth/cli/main.py` — Click CLI group
- Create: `src/thoth/cli/ingest.py` — `thoth ingest <path>`
- Create: `src/thoth/cli/search.py` — `thoth search <query>`
- Create: `src/thoth/cli/evaluate.py` — `thoth evaluate`
- Create: `src/thoth/cli/index.py` — `thoth index list`, `thoth index delete`
- Create: `pyproject.toml` entry point: `thoth = "thoth.cli.main:cli"` (update existing)

---

### Task 8: Demo dataset & end-to-end verification

**Files:**
- Create: `data/demo/` — sample documents (a few PDFs, markdown files, code snippets)
- Create: `data/demo_queries.jsonl` — 5-10 demo queries with expected results
- Create: `scripts/demo.sh` — one-command demo (es-up → ingest → search → rag → evaluate)

**Steps:**
1. Download or create 5-10 small sample documents across formats
2. Run ingestion pipeline
3. Run a few search queries
4. Run RAG query
5. Run evaluation
6. Verify all metrics output correctly

---

### Task 9: Documentation & README

**Files:**
- Create: `README.md`
- Create: `docs/architecture.md` — diagram + description
- Create: `docs/usage.md` — how to run, API docs, CLI reference

---

## Execution Order

```
Task 1  (scaffolding)
   ↓
Task 2  (ingestion) ←─────┐
   ↓                      │
Task 3  (search)          │ (parallel-ish: Tasks 2→3→4 are sequential,
   ↓                      │  Tasks 5, 7 can start after Task 3)
Task 4  (RAG)             │
   ↓                      │
Task 5  (API) ────────────┤
Task 7  (CLI) ────────────┘
   ↓
Task 6  (evaluation)
   ↓
Task 8  (demo + e2e)
   ↓
Task 9  (docs)
```
