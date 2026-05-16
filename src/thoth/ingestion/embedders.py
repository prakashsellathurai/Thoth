from __future__ import annotations

from typing import Protocol

from openai import OpenAI
from tqdm import tqdm

from thoth.models import Document


class Embedder(Protocol):
    def embed(self, documents: list[Document], batch_size: int = 32) -> list[Document]:
        ...


class OpenAIEmbedder:
    def __init__(self, model: str = "text-embedding-3-small", dimensions: int = 1536):
        self.client = OpenAI()
        self.model = model
        self.dimensions = dimensions

    def embed(self, documents: list[Document], batch_size: int = 32) -> list[Document]:
        texts = [doc.text for doc in documents]
        embeddings = []

        for i in tqdm(range(0, len(texts), batch_size), desc="Embedding"):
            batch = texts[i : i + batch_size]
            resp = self.client.embeddings.create(
                model=self.model,
                input=batch,
                dimensions=self.dimensions,
            )
            embeddings.extend([item.embedding for item in resp.data])

        for doc, emb in zip(documents, embeddings):
            doc.embedding = emb

        return documents


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)

    def embed(self, documents: list[Document], batch_size: int = 32) -> list[Document]:
        texts = [doc.text for doc in documents]
        embeddings = self.model.encode(texts, batch_size=batch_size, show_progress_bar=True)
        for doc, emb in zip(documents, embeddings):
            doc.embedding = emb.tolist()
        return documents
