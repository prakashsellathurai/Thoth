# Introduction to Retrieval-Augmented Generation

Retrieval-Augmented Generation (RAG) is a technique that combines information retrieval with text generation.
It works by first retrieving relevant documents from a knowledge base based on a user's query, then feeding
those documents as context to a large language model (LLM) to generate a grounded response.

RAG addresses key limitations of LLMs:
1. **Knowledge cutoff**: LLMs only know what they were trained on. RAG connects them to live, updated data.
2. **Hallucination**: By grounding generation in retrieved context, RAG reduces factual errors.
3. **Explainability**: RAG systems can cite sources, making responses verifiable.

## How RAG Works

1. **Indexing**: Documents are chunked, embedded, and stored in a vector database.
2. **Retrieval**: A user query is embedded and used to search for similar document chunks.
3. **Generation**: Retrieved chunks are combined with the query and sent to an LLM for answer generation.

## Hybrid Search

Modern RAG systems use hybrid search combining:

- **BM25 (keyword search)**: Exact term matching using TF-IDF based scoring.
- **Vector search (semantic search)**: Dense embedding similarity using cosine distance.

Hybrid search via Reciprocal Rank Fusion (RRF) combines both approaches for better recall.
