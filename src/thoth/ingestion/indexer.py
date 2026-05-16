from __future__ import annotations

import os
from typing import Any

from elasticsearch import Elasticsearch
from tqdm import tqdm

from thoth.models import Document

ES_URL = os.getenv("ES_URL", "http://localhost:9200")
INDEX_NAME = "thoth_documents"
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "1536"))


def _get_client() -> Elasticsearch:
    return Elasticsearch(ES_URL)


def create_index(client: Elasticsearch | None = None, force: bool = False):
    if client is None:
        client = _get_client()

    if force and client.indices.exists(index=INDEX_NAME):
        client.indices.delete(index=INDEX_NAME)

    if not client.indices.exists(index=INDEX_NAME):
        mapping = {
            "settings": {
                "number_of_shards": 1,
                "number_of_replicas": 0,
                "index": {
                    "knn": True,
                },
            },
            "mappings": {
                "properties": {
                    "text": {"type": "text"},
                    "metadata": {"type": "object", "enabled": True},
                    "embedding": {
                        "type": "dense_vector",
                        "dims": EMBEDDING_DIM,
                        "index": True,
                        "similarity": "cosine",
                    },
                }
            },
        }
        client.indices.create(index=INDEX_NAME, body=mapping)


class Indexer:
    def __init__(self, client: Elasticsearch | None = None):
        self.client = client or _get_client()

    def index_documents(self, documents: list[Document], batch_size: int = 64) -> dict[str, Any]:
        create_index(self.client)
        success = 0
        failed = 0

        for i in tqdm(range(0, len(documents), batch_size), desc="Indexing"):
            batch = documents[i : i + batch_size]
            bulk_body = []
            for doc in batch:
                doc_id = doc.id or f"{doc.metadata.get('source', 'doc')}-{hash(doc.text) % 10**8}"
                action = {"index": {"_index": INDEX_NAME, "_id": doc_id}}
                source = {"text": doc.text, "metadata": doc.metadata, "embedding": doc.embedding}
                bulk_body.append(action)
                bulk_body.append(source)

            if bulk_body:
                resp = self.client.bulk(operations=bulk_body, refresh=True)
                if resp.get("errors"):
                    for item in resp["items"]:
                        if "error" in item.get("index", {}):
                            failed += 1
                        else:
                            success += 1
                else:
                    success += len(batch)

        return {"indexed": success, "failed": failed}

    def delete_document(self, doc_id: str) -> bool:
        return self.client.delete(index=INDEX_NAME, id=doc_id, ignore=[404]).get("result") == "deleted"
