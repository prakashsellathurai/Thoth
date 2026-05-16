from __future__ import annotations

from thoth.ingestion.chunkers import RecursiveChunker
from thoth.ingestion.embedders import OpenAIEmbedder
from thoth.ingestion.indexer import Indexer
from thoth.ingestion.loaders import BaseLoader, CodeLoader, PDFLoader, TextLoader, WebLoader
from thoth.models import Document


def _get_loader(source: str) -> BaseLoader:
    source_lower = source.lower()
    if source_lower.startswith(("http://", "https://")):
        return WebLoader()
    if source_lower.endswith(".pdf"):
        return PDFLoader()
    if source_lower.endswith((".py", ".js", ".ts", ".rs", ".go", ".java", ".cpp", ".c")):
        return CodeLoader()
    return TextLoader()


class IngestionPipeline:
    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 128,
        embedder: OpenAIEmbedder | None = None,
        indexer: Indexer | None = None,
    ):
        self.chunker = RecursiveChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.embedder = embedder or OpenAIEmbedder()
        self.indexer = indexer or Indexer()

    def run(self, source: str) -> dict:
        loader = _get_loader(source)
        documents = loader.load(source)
        chunks = self.chunker.chunk(documents)
        embedded = self.embedder.embed(chunks)
        result = self.indexer.index_documents(embedded)
        return result

    def run_batch(self, sources: list[str]) -> list[dict]:
        all_docs: list[Document] = []
        for source in sources:
            loader = _get_loader(source)
            all_docs.extend(loader.load(source))

        chunks = self.chunker.chunk(all_docs)
        embedded = self.embedder.embed(chunks)
        result = self.indexer.index_documents(embedded)
        return result
