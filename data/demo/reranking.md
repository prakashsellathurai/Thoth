# Cross-Encoder Reranking

Cross-Encoder reranking is a two-stage retrieval strategy that dramatically improves search quality.

## Why Rerank?

First-stage retrieval (BM25 + vector search) is designed for speed and recall. It retrieves a broad set of
candidate documents (e.g., top 50). A CrossEncoder then precisely scores each candidate by jointly
encoding the query and document together.

## Cross-Encoder vs Bi-Encoder

**Bi-Encoder** (used in first-stage retrieval):
- Encodes query and document independently.
- Produces embeddings that can be precomputed and indexed.
- Fast, but loses cross-attention between query and document.

**Cross-Encoder** (used in reranking):
- Encodes query and document together in a single transformer.
- Much more accurate, but too slow for first-stage retrieval over millions of documents.
- Typically applied to the top 50-100 candidates.

## Model

`cross-encoder/ms-marco-MiniLM-L-6-v2` is a lightweight CrossEncoder trained on the MS MARCO
passage ranking dataset. It provides state-of-the-art reranking quality with reasonable inference speed.

## Impact on Search Quality

Studies show that Cross-Encoder reranking typically improves:
- **nDCG@10**: +10-20% over hybrid search alone
- **MRR**: +15-25% for question answering tasks
- **Precision@10**: +5-15% for information retrieval
