from genrec.pred_checks import check_predictions

CATALOG = {"<a_1><b_1><c_1>", "<a_2><b_2><c_2>", "<a_3><b_3><c_3>"}


def test_clean_rows() -> None:
    recs = [{"predict": ["<a_1><b_1><c_1>", "<a_2><b_2><c_2>"]}]
    assert check_predictions(recs, CATALOG, 2) == {
        "rows": 1,
        "predictions": 2,
        "invalid": 0,
        "empty": 0,
        "rows_with_duplicates": 0,
        "rows_wrong_length": 0,
    }


def test_every_problem_counted_even_after_a_hit() -> None:
    recs = [
        {"predict": ["<a_1><b_1><c_1>", "<a_9><b_9><c_9>", " "]},  # invalid + empty
        {"predict": ["<a_2><b_2><c_2>", "<a_2><b_2><c_2> "]},  # duplicate after strip, short
    ]
    res = check_predictions(recs, CATALOG, 3)
    assert res["predictions"] == 5
    assert res["invalid"] == 1
    assert res["empty"] == 1
    assert res["rows_with_duplicates"] == 1
    assert res["rows_wrong_length"] == 1
