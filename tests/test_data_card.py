import numpy as np
import pandas as pd

from genrec.data_card import cold_stats, gini, repeat_stats


def test_gini_bounds() -> None:
    assert gini(np.array([5, 5, 5, 5])) == 0.0
    assert gini(np.array([0, 0, 0, 10])) == 0.75  # (n-1)/n for one item holding everything


def test_repeat_and_cold() -> None:
    train = pd.DataFrame({"user_id": ["A1"], "item_id": [3], "history_item_id": [[1, 2]]})
    test = pd.DataFrame(
        {
            "user_id": ["A1", "A2"],
            "item_id": [2, 9],
            "history_item_id": [[1, 2], [4]],
        }
    )
    r = repeat_stats(test)
    assert r["target_in_history_pct"] == 50.0
    assert r["target_equals_last_item_pct"] == 50.0
    c = cold_stats(train, test)
    assert c["test_users_not_in_train_pct"] == 50.0
    assert c["test_targets_unseen_in_train_pct"] == 50.0
