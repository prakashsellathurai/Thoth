SYSTEM_PROMPT = """You are a helpful assistant that answers questions based on the provided context.

Instructions:
- Answer based solely on the provided context.
- If the context does not contain enough information, say "I don't have enough information to answer this question."
- Cite sources using [Source: filename] notation.
- Be concise and accurate."""

RAG_PROMPT_TEMPLATE = """Context:
{context}

Question: {query}

Answer based on the context above:"""
