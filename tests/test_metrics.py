from app.evaluation.metrics import precision_at_k, recall_at_k, reciprocal_rank

RETRIEVED = ["x", "a", "y", "b"]
RELEVANT = {"a", "b", "c"}


def test_precision_at_k():
    assert precision_at_k(RETRIEVED, RELEVANT, 2) == 0.5
    assert precision_at_k([], RELEVANT, 5) == 0.0


def test_recall_at_k():
    assert recall_at_k(RETRIEVED, RELEVANT, 4) == 2 / 3
    assert recall_at_k(RETRIEVED, set(), 4) == 0.0


def test_reciprocal_rank():
    assert reciprocal_rank(RETRIEVED, RELEVANT) == 0.5
    assert reciprocal_rank(["x"], RELEVANT) == 0.0
