from __future__ import annotations

from thoth.evaluation.dataset import EvalDataset
from thoth.evaluation.metrics import compute_ndcg, compute_mrr, compute_precision_at_k
from thoth.search.hybrid import HybridSearcher


class Evaluator:
    def __init__(self, searcher: HybridSearcher):
        self.searcher = searcher

    def evaluate(self, dataset: EvalDataset, top_k: int = 10) -> dict:
        all_ndcg = []
        all_mrr = []
        all_precision = []

        for eval_query in dataset.queries:
            results = self.searcher.search(query=eval_query.query, top_k=top_k)
            retrieved_ids = [r["_id"] for r in results]

            relevance = []
            for doc_id in retrieved_ids:
                if eval_query.relevance_scores:
                    if doc_id in eval_query.relevant_ids:
                        idx = eval_query.relevant_ids.index(doc_id)
                        relevance.append(eval_query.relevance_scores[idx])
                    else:
                        relevance.append(0.0)
                else:
                    relevance.append(1.0 if doc_id in eval_query.relevant_ids else 0.0)

            all_ndcg.append(compute_ndcg(relevance, k=top_k))
            all_mrr.append(compute_mrr(relevance))
            all_precision.append(compute_precision_at_k(relevance, k=top_k))

        return {
            f"nDCG@{top_k}": sum(all_ndcg) / len(all_ndcg) if all_ndcg else 0.0,
            f"MRR": sum(all_mrr) / len(all_mrr) if all_mrr else 0.0,
            f"Precision@{top_k}": sum(all_precision) / len(all_precision) if all_precision else 0.0,
            f"num_queries": len(all_ndcg),
        }

    def compare_strategies(self, dataset: EvalDataset, top_k: int = 10) -> dict:
        strategies = {
            "bm25_only": self.searcher.search_bm25_only,
            "vector_only": self.searcher.search_vector_only,
            "hybrid": self.searcher.search,
        }
        results = {}
        for name, search_fn in strategies.items():
            ndcg_scores = []
            mrr_scores = []
            prec_scores = []

            for eval_query in dataset.queries:
                if name == "hybrid":
                    raw = search_fn(query=eval_query.query, top_k=top_k)
                else:
                    raw = search_fn(query=eval_query.query, top_k=top_k)
                retrieved_ids = [r["_id"] for r in raw]

                relevance = []
                for doc_id in retrieved_ids:
                    if eval_query.relevance_scores and doc_id in eval_query.relevant_ids:
                        idx = eval_query.relevant_ids.index(doc_id)
                        relevance.append(eval_query.relevance_scores[idx])
                    else:
                        relevance.append(1.0 if doc_id in eval_query.relevant_ids else 0.0)

                ndcg_scores.append(compute_ndcg(relevance, k=top_k))
                mrr_scores.append(compute_mrr(relevance))
                prec_scores.append(compute_precision_at_k(relevance, k=top_k))

            results[name] = {
                f"nDCG@{top_k}": sum(ndcg_scores) / len(ndcg_scores) if ndcg_scores else 0.0,
                "MRR": sum(mrr_scores) / len(mrr_scores) if mrr_scores else 0.0,
                f"Precision@{top_k}": sum(prec_scores) / len(prec_scores) if prec_scores else 0.0,
            }

        return results
