from __future__ import annotations

from functools import lru_cache

from thoth.ingestion.indexer import Indexer
from thoth.ingestion.pipeline import IngestionPipeline
from thoth.search.hybrid import HybridSearcher
from thoth.rag.generator import RAGGenerator
from thoth.search.reranker import CrossEncoderReranker


@lru_cache
def get_searcher() -> HybridSearcher:
    reranker = CrossEncoderReranker()
    return HybridSearcher(reranker=reranker)


@lru_cache
def get_rag_generator() -> RAGGenerator:
    return RAGGenerator()


@lru_cache
def get_indexer() -> Indexer:
    return Indexer()


@lru_cache
def get_pipeline() -> IngestionPipeline:
    return IngestionPipeline()
