from __future__ import annotations

from openai import OpenAI

from thoth.search.client import SearchClient
from thoth.search.fusion import rrf_fusion
from thoth.search.reranker import CrossEncoderReranker

INDEX_NAME = "thoth_documents"


class HybridSearcher:
    def __init__(
        self,
        client: SearchClient | None = None,
        reranker: CrossEncoderReranker | None = None,
        embedding_model: str = "text-embedding-3-small",
    ):
        self.client = client or SearchClient()
        self.reranker = reranker
        self.openai = OpenAI()
        self.embedding_model = embedding_model

    def _embed_query(self, query: str) -> list[float]:
        resp = self.openai.embeddings.create(
            model=self.embedding_model,
            input=[query],
        )
        return resp.data[0].embedding

    def search(
        self,
        query: str,
        top_k: int = 10,
        rerank_top_k: int = 50,
        fusion_k: int = 60,
        use_reranker: bool = True,
    ) -> list[dict]:
        vector = self._embed_query(query)

        bm25_results = self.client.search_bm25(INDEX_NAME, query, top_k=rerank_top_k)
        vector_results = self.client.search_knn(INDEX_NAME, vector, top_k=rerank_top_k)

        fused = rrf_fusion(bm25_results, vector_results, k=fusion_k, top_k=rerank_top_k)

        if use_reranker and self.reranker and fused:
            fused = self.reranker.rerank(query, fused, top_k=top_k)

        return fused[:top_k]

    def search_bm25_only(self, query: str, top_k: int = 10) -> list[dict]:
        return self.client.search_bm25(INDEX_NAME, query, top_k=top_k)

    def search_vector_only(self, query: str, top_k: int = 10) -> list[dict]:
        vector = self._embed_query(query)
        return self.client.search_knn(INDEX_NAME, vector, top_k=top_k)
