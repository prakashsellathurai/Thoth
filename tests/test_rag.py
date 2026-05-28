from thoth.models import SearchResult
from thoth.rag.context import ContextBuilder


def test_context_builder_empty():
    builder = ContextBuilder()
    context = builder.build([], "test query")
    assert context == ""


def test_context_builder_with_results():
    builder = ContextBuilder()
    results = [
        SearchResult(id="1", text="doc content", metadata={"filename": "test.md"}, score=0.9),
    ]
    context = builder.build(results, "test")
    assert "doc content" in context
    assert "[Source: test.md]" in context


def test_context_builder_truncates():
    builder = ContextBuilder(max_tokens=1)
    results = [
        SearchResult(id="1", text="a" * 500, metadata={"filename": "a.md"}, score=0.9),
        SearchResult(id="2", text="b" * 500, metadata={"filename": "b.md"}, score=0.8),
    ]
    context = builder.build(results, "test")
    assert "b.md" not in context
