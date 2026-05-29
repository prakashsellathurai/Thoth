from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from thoth.api.routes import documents, search

app = FastAPI(
    title="Thoth RAG Search Engine",
    version="0.1.0",
    description="Enterprise hybrid search engine with BM25 + vector search, reranking, and RAG.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(search.router, prefix="/api", tags=["search"])
app.include_router(documents.router, prefix="/api", tags=["documents"])


@app.get("/api/health")
async def health():
    return {"status": "ok"}
