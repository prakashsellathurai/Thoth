from thoth.search.fusion import rrf_fusion


def test_rrf_fusion_empty():
    result = rrf_fusion([], [], top_k=10)
    assert result == []


def test_rrf_fusion_single_source():
    bm25 = [{"_id": "1", "_source": {"text": "doc1"}}]
    result = rrf_fusion(bm25, [], top_k=10)
    assert len(result) == 1
    assert result[0]["_id"] == "1"


def test_rrf_fusion_combined():
    bm25 = [
        {"_id": "a", "_source": {"text": "doc a"}},
        {"_id": "b", "_source": {"text": "doc b"}},
    ]
    vector = [
        {"_id": "c", "_source": {"text": "doc c"}},
        {"_id": "b", "_source": {"text": "doc b"}},
    ]
    result = rrf_fusion(bm25, vector, top_k=10)
    assert len(result) == 3
    ids = [r["_id"] for r in result]
    assert ids[0] == "b"  # appears in both, highest RRF score


def test_rrf_fusion_respects_top_k():
    bm25 = [{"_id": str(i), "_source": {"text": f"doc {i}"}} for i in range(20)]
    result = rrf_fusion(bm25, [], top_k=5)
    assert len(result) == 5
