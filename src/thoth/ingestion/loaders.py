from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from thoth.models import Document


class BaseLoader(ABC):
    @abstractmethod
    def load(self, source: str) -> list[Document]:
        ...


class TextLoader(BaseLoader):
    def load(self, source: str) -> list[Document]:
        path = Path(source)
        text = path.read_text(encoding="utf-8")
        return [
            Document(
                text=text,
                metadata={"source": str(path), "filename": path.name, "type": "text"},
            )
        ]


class PDFLoader(BaseLoader):
    def load(self, source: str) -> list[Document]:
        from pypdf import PdfReader

        path = Path(source)
        reader = PdfReader(str(path))
        pages = []
        for i, page in enumerate(reader.pages):
            text = page.extract_text()
            if text.strip():
                pages.append(
                    Document(
                        text=text,
                        metadata={
                            "source": str(path),
                            "filename": path.name,
                            "page": i + 1,
                            "type": "pdf",
                        },
                    )
                )
        return pages


class WebLoader(BaseLoader):
    def load(self, source: str) -> list[Document]:
        import httpx
        from bs4 import BeautifulSoup

        resp = httpx.get(source, timeout=30)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()
        text = soup.get_text(separator="\n", strip=True)
        return [
            Document(
                text=text,
                metadata={"source": source, "url": source, "type": "web"},
            )
        ]


class CodeLoader(BaseLoader):
    LANGUAGE_MAP = {
        ".py": "python",
        ".js": "javascript",
        ".ts": "typescript",
        ".rs": "rust",
        ".go": "go",
        ".java": "java",
        ".cpp": "cpp",
        ".hpp": "cpp",
        ".c": "c",
        ".h": "c",
    }

    def load(self, source: str) -> list[Document]:
        path = Path(source)
        ext = path.suffix
        language = self.LANGUAGE_MAP.get(ext, "text")
        source_code = path.read_text(encoding="utf-8")
        chunks = self._chunk_by_function(source_code, language) if language != "text" else [source_code]
        return [
            Document(
                text=chunk,
                metadata={
                    "source": str(path),
                    "filename": path.name,
                    "language": language,
                    "type": "code",
                },
            )
            for chunk in chunks
        ]

    def _chunk_by_function(self, source: str, language: str) -> list[str]:
        try:
            import tree_sitter
            import tree_sitter_languages

            parser = tree_sitter_languages.get_parser(language)
            tree = parser.parse(bytes(source, "utf-8"))
            root = tree.root_node
            chunks = []
            for child in root.children:
                if child.type in ("function_definition", "class_definition", "method_definition"):
                    chunks.append(source[child.start_byte : child.end_byte])
            return chunks if chunks else [source]
        except ImportError:
            return [source]
