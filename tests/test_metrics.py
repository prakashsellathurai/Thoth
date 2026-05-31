from thoth.evaluation.metrics import compute_ndcg, compute_mrr, compute_precision_at_k


def test_ndcg_perfect():
    assert compute_ndcg([3, 2, 1], k=3) == 1.0


def test_ndcg_zero():
    assert compute_ndcg([], k=10) == 0.0


def test_ndcg_partial():
    ndcg = compute_ndcg([3, 0, 0], k=3)
    assert 0 < ndcg < 1


def test_mrr_first_relevant():
    assert compute_mrr([1, 0, 0]) == 1.0


def test_mrr_second_relevant():
    assert compute_mrr([0, 1, 0]) == 0.5


def test_mrr_not_found():
    assert compute_mrr([0, 0, 0]) == 0.0


def test_precision_at_k():
    assert compute_precision_at_k([1, 1, 0, 0], k=4) == 0.5


def test_precision_at_k_empty():
    assert compute_precision_at_k([], k=10) == 0.0


def test_precision_at_k_all_relevant():
    assert compute_precision_at_k([1, 1, 1], k=3) == 1.0
