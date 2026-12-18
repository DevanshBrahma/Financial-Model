import numpy as np
import pandas as pd

from indicators import add_indicators
from model import prepare_train_test_data
from walk_forward import year_folds


def _index(start="2019-01-01", end="2022-12-31"):
    return pd.bdate_range(start, end)


def test_year_folds_cover_each_year_once_and_never_overlap():
    index = _index()
    folds = year_folds(index, [2020, 2021, 2022])
    assert [f[0] for f in folds] == [2020, 2021, 2022]
    for year, start, end in folds:
        assert set(index[start:end].year) == {year}
    # Consecutive test windows touch but do not overlap
    assert folds[0][2] == folds[1][1]
    assert folds[1][2] == folds[2][1]


def test_year_fold_training_rows_all_come_before_the_test_year():
    index = _index()
    for year, start, _ in year_folds(index, [2021]):
        assert index[start - 1].year == 2020  # last training row is the day before the test year


def test_test_window_length_matches_requested_end():
    rng = np.random.default_rng(0)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 400)))
    df = add_indicators(pd.DataFrame({"Close": close}, index=pd.bdate_range("2019-01-01", periods=400)))
    split, end = 250, 300

    _, _, X_test, y_test, _, split_out = prepare_train_test_data(
        df, seq_length=20, split_idx=split, test_end=end
    )
    assert split_out == split
    assert len(X_test) == end - split
    assert len(y_test) == end - split


def test_training_data_does_not_depend_on_test_window_end():
    rng = np.random.default_rng(1)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 400)))
    df = add_indicators(pd.DataFrame({"Close": close}, index=pd.bdate_range("2019-01-01", periods=400)))

    X_a, y_a, *_ = prepare_train_test_data(df, seq_length=20, split_idx=250, test_end=300)
    X_b, y_b, *_ = prepare_train_test_data(df, seq_length=20, split_idx=250, test_end=350)
    assert np.array_equal(X_a, X_b)
    assert np.array_equal(y_a, y_b)
