from __future__ import annotations

from sentence_transformers import CrossEncoder


class CrossEncoderReranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, results: list[dict], top_k: int = 10) -> list[dict]:
        if not results:
            return results

        pairs = [(query, hit["_source"]["text"]) for hit in results]
        scores = self.model.predict(pairs)

        for hit, score in zip(results, scores):
            hit["_score"] = float(score)

        reranked = sorted(results, key=lambda x: x["_score"], reverse=True)
        return reranked[:top_k]
