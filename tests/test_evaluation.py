import numpy as np
import pandas as pd
import pytest

from evaluation import baseline_return_forecasts, forecast_metrics, summarize_runs


def test_rmse_and_mae_known_values():
    m = forecast_metrics([1.0, 2.0], [0.0, 0.0])
    assert m["RMSE"] == pytest.approx(np.sqrt(2.5))
    assert m["MAE"] == pytest.approx(1.5)


def test_directional_accuracy_counts_matching_signs():
    actual = [0.1, -0.1, 0.2, -0.3]
    predicted = [0.05, 0.1, 0.3, -0.2]  # signs match on days 1, 3, 4
    assert forecast_metrics(actual, predicted)["Directional_Accuracy"] == pytest.approx(0.75)


def test_zero_forecast_counts_as_down():
    m = forecast_metrics([-0.1], [0.0])
    assert m["Directional_Accuracy"] == 1.0
    assert m["Predicted_Up_Share"] == 0.0


def test_predicted_up_share_flags_collapsed_model():
    # A model that always forecasts "up" has up-share 1.0 whatever the outcomes.
    m = forecast_metrics([0.1, -0.2, 0.3, -0.4], [0.5, 0.5, 0.5, 0.5])
    assert m["Predicted_Up_Share"] == 1.0
    assert m["Directional_Accuracy"] == pytest.approx(0.5)


def test_metrics_reject_mismatched_lengths():
    with pytest.raises(ValueError):
        forecast_metrics([1.0, 2.0], [1.0])


def test_baselines_use_only_past_data():
    rng = np.random.default_rng(3)
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 80))))
    df = pd.DataFrame({"Close": close})
    split = 50

    base = baseline_return_forecasts(df, split, ma_window=5)
    yesterday = base["Yesterday's return"]
    moving_avg = base["Moving average (5d)"]

    # Forecast for day 50 uses data through day 49 only.
    assert yesterday[0] == pytest.approx(np.log(close[49] / close[48]))
    assert moving_avg[0] == pytest.approx(np.log(close[45:50].mean() / close[49]))

    # Changing prices from day 50 onward must not change the first forecast.
    altered = df.copy()
    altered.iloc[50:, 0] *= 10.0
    base2 = baseline_return_forecasts(altered, split, ma_window=5)
    assert base2["Yesterday's return"][0] == pytest.approx(yesterday[0])
    assert base2["Moving average (5d)"][0] == pytest.approx(moving_avg[0])


def test_training_mean_baseline_ignores_test_period():
    rng = np.random.default_rng(5)
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0.001, 0.01, 80))))
    df = pd.DataFrame({"Close": close})
    split = 50

    base = baseline_return_forecasts(df, split, ma_window=5)
    expected = np.log(close).diff().iloc[1:split].mean()
    assert np.allclose(base["Training mean return"], expected)

    altered = df.copy()
    altered.iloc[50:, 0] *= 10.0
    base2 = baseline_return_forecasts(altered, split, ma_window=5)
    assert np.allclose(base2["Training mean return"], base["Training mean return"])


def test_summarize_runs_mean_and_std():
    summary = summarize_runs([{"RMSE": 1.0}, {"RMSE": 3.0}])
    mean, std = summary["RMSE"]
    assert mean == pytest.approx(2.0)
    assert std == pytest.approx(1.0)
