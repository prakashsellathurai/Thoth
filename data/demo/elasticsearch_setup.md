# Elasticsearch for Hybrid Search

Elasticsearch 8.x supports both traditional full-text search and vector search in a single index.

## Dense Vector Support

Elasticsearch's `dense_vector` field type stores dense embeddings and supports:

- **HNSW indexing**: Hierarchical Navigable Small World graphs for fast approximate nearest neighbor search.
- **Cosine similarity**: Built-in support for cosine, dot_product, and L2 distance metrics.
- **Filtered kNN**: Vector search combined with optional filters on metadata fields.

## Configuration

```json
{
  "mappings": {
    "properties": {
      "embedding": {
        "type": "dense_vector",
        "dims": 1536,
        "index": true,
        "similarity": "cosine"
      },
      "text": {
        "type": "text"
      }
    }
  }
}
```

## Hybrid Query Pattern

A hybrid search combines a `match` query (BM25) with a `knn` query. Results are fused using RRF.

## RRF (Reciprocal Rank Fusion)

RRF combines ranked lists from different retrieval methods:

```
score = 1 / (k + rank_bm25) + 1 / (k + rank_vector)
```

Where `k` is a constant (typically 60) that prevents vanishing scores for high ranks.
