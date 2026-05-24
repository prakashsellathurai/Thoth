from thoth.search.reranker import CrossEncoderReranker


def test_reranker_empty_results():
    reranker = CrossEncoderReranker()
    result = reranker.rerank("test query", [], top_k=10)
    assert result == []
