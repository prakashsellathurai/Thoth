from __future__ import annotations

import json
from dataclasses import dataclass


@dataclass
class EvalQuery:
    query: str
    relevant_ids: list[str]
    relevance_scores: list[float] | None = None


class EvalDataset:
    def __init__(self, queries: list[EvalQuery]):
        self.queries = queries

    @classmethod
    def from_jsonl(cls, path: str) -> EvalDataset:
        queries = []
        with open(path) as f:
            for line in f:
                data = json.loads(line)
                queries.append(
                    EvalQuery(
                        query=data["query"],
                        relevant_ids=data["relevant_ids"],
                        relevance_scores=data.get("relevance_scores"),
                    )
                )
        return cls(queries)
