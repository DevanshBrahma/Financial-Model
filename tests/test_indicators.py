import numpy as np
import pandas as pd

from indicators import add_indicators


def _random_walk_prices(n: int = 200, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    index = pd.bdate_range("2020-01-01", periods=n)
    return pd.DataFrame({"Close": close}, index=index)


def test_rsi_is_100_on_strictly_rising_prices():
    df = pd.DataFrame({"Close": np.arange(1.0, 101.0)})
    out = add_indicators(df)
    assert np.allclose(out["RSI"].values, 100.0)


def test_log_return_matches_definition():
    df = _random_walk_prices()
    out = add_indicators(df)
    expected = np.log(df["Close"]).diff().loc[out.index]
    assert np.allclose(out["Log_Return"].values, expected.values)


def test_add_indicators_does_not_mutate_input():
    df = _random_walk_prices()
    before = df.copy()
    add_indicators(df)
    pd.testing.assert_frame_equal(df, before)


def test_indicators_do_not_use_future_prices():
    # Changing prices from day 150 onward must not change any indicator
    # or return computed for days before 150. That is the no-lookahead check.
    df = _random_walk_prices()
    changed = df.copy()
    changed.iloc[150:, changed.columns.get_loc("Close")] *= 3.0

    original = add_indicators(df)
    altered = add_indicators(changed)
    cutoff = df.index[150]

    past_original = original.loc[original.index < cutoff]
    past_altered = altered.loc[altered.index < cutoff]
    pd.testing.assert_frame_equal(past_original, past_altered)
