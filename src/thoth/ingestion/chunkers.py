from __future__ import annotations

import re
from typing import Protocol

from thoth.models import Document


class Chunker(Protocol):
    def chunk(self, documents: list[Document]) -> list[Document]:
        ...


class RecursiveChunker:
    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 128):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk(self, documents: list[Document]) -> list[Document]:
        chunked = []
        for doc in documents:
            chunks = self._split_text(doc.text)
            for i, chunk_text in enumerate(chunks):
                chunked.append(
                    Document(
                        text=chunk_text,
                        metadata={**doc.metadata, "chunk": i},
                    )
                )
        return chunked

    def _split_text(self, text: str) -> list[str]:
        separators = ["\n\n", "\n", ". ", " ", ""]
        chunks = []
        start = 0
        text_len = self._estimate_tokens(text)

        while start < text_len:
            end = min(start + self.chunk_size, text_len)
            chunk_end = self._find_chunk_end(text, start, end, separators)
            chunk_text = text[start:chunk_end].strip()
            if chunk_text:
                chunks.append(chunk_text)
            start = chunk_end - self.chunk_overlap if chunk_end - self.chunk_overlap > start + 1 else chunk_end
        return chunks

    def _find_chunk_end(self, text: str, start: int, end: int, separators: list[str]) -> int:
        if end >= len(text):
            return len(text)
        for sep in separators:
            if not sep:
                return end
            pos = text.rfind(sep, start, end)
            if pos != -1:
                return pos + len(sep)
        return end

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        return len(text)
