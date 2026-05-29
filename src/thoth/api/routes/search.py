from __future__ import annotations

from fastapi import APIRouter, HTTPException

from thoth.api.deps import get_rag_generator, get_searcher
from thoth.models import RAGResponse, SearchQuery, SearchResult

router = APIRouter()


@router.post("/search", response_model=list[SearchResult])
async def search(query: SearchQuery):
    searcher = get_searcher()
    try:
        results = searcher.search(
            query=query.query,
            top_k=query.top_k,
            rerank_top_k=query.rerank_top_k,
            fusion_k=query.fusion_k,
            use_reranker=query.use_reranker,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return [
        SearchResult(
            id=r["_id"],
            text=r["_source"]["text"],
            metadata=r["_source"]["metadata"],
            score=r["_score"],
        )
        for r in results
    ]


@router.post("/rag", response_model=RAGResponse)
async def rag(query: SearchQuery):
    searcher = get_searcher()
    generator = get_rag_generator()

    try:
        results = searcher.search(
            query=query.query,
            top_k=query.top_k,
            rerank_top_k=query.rerank_top_k,
            fusion_k=query.fusion_k,
            use_reranker=query.use_reranker,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Search failed: {e}")

    search_results = [
        SearchResult(
            id=r["_id"],
            text=r["_source"]["text"],
            metadata=r["_source"]["metadata"],
            score=r["_score"],
        )
        for r in results
    ]

    try:
        response = generator.generate(query=query.query, results=search_results)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"RAG generation failed: {e}")

    return response
