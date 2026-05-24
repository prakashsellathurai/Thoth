from __future__ import annotations


def rrf_fusion(
    bm25_results: list[dict],
    vector_results: list[dict],
    k: int = 60,
    top_k: int = 10,
) -> list[dict]:
    scores: dict[str, dict] = {}

    for rank, hit in enumerate(bm25_results):
        doc_id = hit["_id"]
        if doc_id not in scores:
            scores[doc_id] = {**hit, "_score": 0.0, "_source": hit["_source"]}
        scores[doc_id]["_score"] += 1.0 / (k + rank + 1)

    for rank, hit in enumerate(vector_results):
        doc_id = hit["_id"]
        if doc_id not in scores:
            scores[doc_id] = {**hit, "_score": 0.0, "_source": hit["_source"]}
        scores[doc_id]["_score"] += 1.0 / (k + rank + 1)

    ranked = sorted(scores.values(), key=lambda x: x["_score"], reverse=True)
    return ranked[:top_k]
