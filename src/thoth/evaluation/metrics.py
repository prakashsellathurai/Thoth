from __future__ import annotations

import numpy as np


def compute_ndcg(relevance: list[float], k: int = 10) -> float:
    if not relevance:
        return 0.0

    relevance = relevance[:k]
    dcg = sum((2**rel - 1) / np.log2(i + 2) for i, rel in enumerate(relevance))
    ideal = sorted(relevance, reverse=True)
    idcg = sum((2**rel - 1) / np.log2(i + 2) for i, rel in enumerate(ideal))

    return float(dcg / idcg) if idcg > 0 else 0.0


def compute_mrr(relevance: list[float]) -> float:
    for i, rel in enumerate(relevance):
        if rel > 0:
            return 1.0 / (i + 1)
    return 0.0


def compute_precision_at_k(relevance: list[float], k: int = 10) -> float:
    if not relevance:
        return 0.0
    relevant = sum(1 for rel in relevance[:k] if rel > 0)
    return relevant / k
