from genrec.baselines import popularity_ranking


def test_most_frequent_first() -> None:
    sids = ["b", "a", "b", "c", "b", "a"]
    assert popularity_ranking(sids, 2) == ["b", "a"]


def test_ties_broken_by_sid_not_row_order() -> None:
    assert popularity_ranking(["z", "a"], 2) == ["a", "z"]
    assert popularity_ranking(["a", "z"], 2) == ["a", "z"]


def test_k_larger_than_catalog() -> None:
    assert popularity_ranking(["a", "a", "b"], 50) == ["a", "b"]
