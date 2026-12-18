import numpy as np
import pandas as pd

from indicators import add_indicators
from model import create_sequences, prepare_train_test_data


def _processed_prices(n: int = 300, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    index = pd.bdate_range("2019-01-01", periods=n)
    return add_indicators(pd.DataFrame({"Close": close}, index=index))


def test_create_sequences_window_ends_before_target():
    features = np.arange(10, dtype=float).reshape(10, 1)
    target = np.arange(10, dtype=float)
    X, y = create_sequences(features, target, seq_length=3)

    # The first window is rows 0-2, and it predicts row 3.
    assert np.array_equal(X[0].ravel(), [0.0, 1.0, 2.0])
    assert y[0] == 3.0
    assert X.shape == (7, 3, 1)


def test_targets_are_next_day_log_returns():
    df = _processed_prices()
    seq = 20
    X_train, y_train, _, _, target_scaler, split_idx = prepare_train_test_data(
        df, seq_length=seq, train_ratio=0.8
    )
    unscaled = target_scaler.inverse_transform(y_train).ravel()
    expected = df["Log_Return"].values[seq:split_idx]
    assert np.allclose(unscaled, expected)


def test_training_data_does_not_depend_on_test_period():
    # Scalers are fit on the training split only, so changing any test-period
    # value must leave the training arrays exactly unchanged.
    df = _processed_prices()
    seq = 20
    split_idx = int(len(df) * 0.8)

    changed = df.copy()
    cols = [c for c in changed.columns]
    changed.iloc[split_idx:, changed.columns.get_indexer(cols)] *= 5.0

    X1, y1, *_ = prepare_train_test_data(df, seq_length=seq, train_ratio=0.8)
    X2, y2, *_ = prepare_train_test_data(changed, seq_length=seq, train_ratio=0.8)
    assert np.array_equal(X1, X2)
    assert np.array_equal(y1, y2)
