"""Forecast metrics and simple baselines for next-day log returns.

Every forecast for day t uses only data up to day t-1, so the baselines
are fair comparisons for the LSTM.
"""

import numpy as np
import pandas as pd

try:
    from .config import BASELINE_MA_WINDOW
except ImportError:
    from config import BASELINE_MA_WINDOW


def forecast_metrics(actual, predicted) -> dict:
    """RMSE, MAE, and directional accuracy for return forecasts.

    A forecast counts as "up" only when it is strictly positive, so a
    forecast of exactly zero counts as "down". Directional accuracy is the
    share of days where the forecast and the actual return have the same sign.
    """
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if actual.shape != predicted.shape:
        raise ValueError("actual and predicted must have the same length.")
    if actual.size == 0:
        raise ValueError("Cannot compute forecast metrics on an empty series.")

    error = actual - predicted
    return {
        "RMSE": float(np.sqrt(np.mean(error**2))),
        "MAE": float(np.mean(np.abs(error))),
        "Directional_Accuracy": float(np.mean((actual > 0) == (predicted > 0))),
        # Share of days forecast as "up". A value near 0 or 1 means the model
        # has collapsed to one answer, and its accuracy is just the base rate.
        "Predicted_Up_Share": float(np.mean(predicted > 0)),
    }


def up_day_share(actual) -> float:
    """Share of days with a positive return. A model that always says "up" scores this."""
    actual = np.asarray(actual, dtype=float)
    return float(np.mean(actual > 0))


def baseline_return_forecasts(
    df: pd.DataFrame,
    split_idx: int,
    ma_window: int = BASELINE_MA_WINDOW,
    test_end: int = None,
) -> dict:
    """Next-day return forecasts for the out-of-sample rows, df.iloc[split_idx:test_end].

    - "Yesterday's return": forecast today's return to be yesterday's return.
    - "Moving average": forecast tomorrow's close to be the average of the
      last `ma_window` closes, then convert that to a log return from today's close.
    - "Training mean return": forecast every day as the average log return
      over the training split only. Its sign is a constant "up" or "down" call.
    """
    close = df["Close"]
    log_return = np.log(close).diff()
    ma = close.rolling(window=ma_window).mean()
    train_mean = log_return.iloc[:split_idx].mean()

    forecasts = {
        "Yesterday's return": log_return.shift(1),
        f"Moving average ({ma_window}d)": np.log(ma.shift(1) / close.shift(1)),
        "Training mean return": pd.Series(train_mean, index=df.index),
    }
    return {name: series.iloc[split_idx:test_end].values for name, series in forecasts.items()}


def summarize_runs(runs: list) -> dict:
    """Mean and standard deviation of each metric across repeated runs (e.g. seeds)."""
    if not runs:
        raise ValueError("summarize_runs needs at least one run.")
    summary = {}
    for key in runs[0]:
        values = np.array([run[key] for run in runs], dtype=float)
        summary[key] = (float(values.mean()), float(values.std(ddof=0)))
    return summary
