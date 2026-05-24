from __future__ import annotations

import os

from elasticsearch import Elasticsearch

ES_URL = os.getenv("ES_URL", "http://localhost:9200")


def get_es_client() -> Elasticsearch:
    return Elasticsearch(ES_URL)


class SearchClient:
    def __init__(self, client: Elasticsearch | None = None):
        self.client = client or get_es_client()

    def search_bm25(self, index: str, query: str, top_k: int = 10) -> list[dict]:
        body = {
            "query": {"match": {"text": query}},
            "size": top_k,
        }
        resp = self.client.search(index=index, body=body)
        return resp["hits"]["hits"]

    def search_knn(self, index: str, vector: list[float], top_k: int = 10) -> list[dict]:
        body = {
            "knn": {
                "field": "embedding",
                "query_vector": vector,
                "k": top_k,
                "num_candidates": top_k * 2,
            },
            "size": top_k,
        }
        resp = self.client.search(index=index, body=body)
        return resp["hits"]["hits"]
