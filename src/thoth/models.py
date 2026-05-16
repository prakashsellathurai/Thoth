from __future__ import annotations

from typing import Any

from pydantic import BaseModel


class Document(BaseModel):
    id: str | None = None
    text: str
    metadata: dict[str, Any] = {}
    embedding: list[float] | None = None


class SearchQuery(BaseModel):
    query: str
    top_k: int = 10
    rerank_top_k: int = 50
    fusion_k: int = 60
    use_reranker: bool = True


class SearchResult(BaseModel):
    id: str
    text: str
    metadata: dict[str, Any]
    score: float


class RAGResponse(BaseModel):
    answer: str
    sources: list[SearchResult]


class IngestResponse(BaseModel):
    indexed: int
    failed: int
