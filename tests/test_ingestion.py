from pathlib import Path

from thoth.ingestion.chunkers import RecursiveChunker
from thoth.ingestion.loaders import TextLoader, PDFLoader
from thoth.models import Document


def test_text_loader(tmp_path: Path):
    f = tmp_path / "test.txt"
    f.write_text("hello world")
    docs = TextLoader().load(str(f))
    assert len(docs) == 1
    assert docs[0].text == "hello world"
    assert docs[0].metadata["type"] == "text"


def test_recursive_chunker_small_text():
    doc = Document(text="short text")
    chunker = RecursiveChunker(chunk_size=512, chunk_overlap=128)
    chunks = chunker.chunk([doc])
    assert len(chunks) == 1
    assert chunks[0].text == "short text"


def test_recursive_chunker_long_text():
    text = "word " * 1000
    doc = Document(text=text)
    chunker = RecursiveChunker(chunk_size=100, chunk_overlap=20)
    chunks = chunker.chunk([doc])
    assert len(chunks) > 1
    for c in chunks:
        assert len(c.text) > 0


def test_pdf_loader_not_found():
    loader = PDFLoader()
    try:
        loader.load("/nonexistent/test.pdf")
        assert False, "Should have raised"
    except FileNotFoundError:
        pass
