from citesight.evaluation import metrics as M


def test_recall_at_k():
    assert M.recall_at_k(["a", "b", "c", "d"], ["b", "z"], 5) == 0.5
    assert M.recall_at_k(["a"], [], 5) == 0.0


def test_hit_rate():
    assert M.hit_rate(["a", "b", "c"], ["c"], 5) == 1.0
    assert M.hit_rate(["a", "b", "c"], ["z"], 5) == 0.0
    assert M.hit_rate(["a", "b", "c"], ["c"], 2) == 0.0  # c is outside top-2


def test_precision_at_k():
    assert M.precision_at_k(["a", "b", "c", "d"], ["a", "c"], 4) == 0.5
    assert M.precision_at_k([], ["a"], 0) == 0.0


def test_mrr():
    assert M.mrr(["a", "b", "c"], ["b"]) == 0.5
    assert M.mrr(["a", "b"], ["z"]) == 0.0


def test_ndcg_perfect_ranking_is_one():
    assert abs(M.ndcg_at_k(["a", "b", "c"], ["a", "b", "c"], 3) - 1.0) < 1e-9


def test_ndcg_rewards_higher_rank():
    top = M.ndcg_at_k(["a", "x", "y"], ["a"], 3)
    low = M.ndcg_at_k(["x", "y", "a"], ["a"], 3)
    assert top > low
