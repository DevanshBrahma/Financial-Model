# Changelog

## 2026-12-18 — Walk-forward evaluation

### Added
- `src/walk_forward.py`: for each test year (2021–2024), trains only on earlier data and tests on that year, for 13 tickers. Output: `outputs/walk_forward_results.csv`, with per-year counts printed.
- `split_idx` and `test_end` options in `prepare_train_test_data`, `train_lstm_and_predict`, and `baseline_return_forecasts`, so the test window can be any slice of the data.
- Tests for year-fold boundaries, test-window length, and training data that doesn't depend on the test window's end (15 → 19 tests).

### Results (52 ticker-year tests)
- LSTM directional accuracy averaged 50.0%, against 52.8% for always-up. It beat always-up in 13 of 52 tests (one-sided binomial p ≈ 0.0002).
- LSTM RMSE beat the training-mean baseline in 20 of 52 tests (p ≈ 0.06), and was slightly worse on average.
- LSTM ROI beat buy and hold in 15 of 52 tests (p ≈ 0.002).

## 2026-12-18 — Multi-ticker evaluation and reproducible runs

### Added
- `--tickers` flag (default: 13 large US stocks across sectors). Each ticker is evaluated with the same split and seeds, and the results are saved to `outputs/summary_by_ticker.csv` and `outputs/forecast_results_<TICKER>.csv`.
- A cross-ticker summary: how often the LSTM beats each baseline, and the median accuracy and ROI.
- Ticker failures (for example, no data returned) are reported and skipped, so one bad ticker doesn't stop the run.

### Fixed
- **Reproducibility:** TensorFlow's deterministic-ops mode is now enabled and Python, NumPy, and TensorFlow are seeded together. Before this, identical AAPL runs gave LSTM ROI between 6% and 21%.

### Results (13 tickers, 2023-08-21 to 2024-12-30, 343 days each)
- LSTM RMSE below the training-mean baseline: 1 of 13.
- LSTM directional accuracy above always-up: 2 of 13.
- LSTM ROI above buy and hold: 3 of 13.
- The AAPL numbers in the entry below came from runs before the determinism fix. They are superseded by the README's current AAPL figures (LSTM ROI 29.4%, directional accuracy 53.9%).

## 2026-12-18 — Methodology: return target, baselines, honest evaluation

### Changed
- **Forecast target (`src/model.py`, `src/indicators.py`):** the LSTM now predicts next-day log return instead of the price level. The implied price is `Prev_Close * exp(predicted return)`, so the backtest is unchanged.
- **Scaling (`src/model.py`):** the return target uses `StandardScaler`, fit on the training split only.
- **Runs (`src/main.py`):** the LSTM is trained once per seed (`--seeds`, default 42, 43, 44) and reported as mean ± std.
- **Requirements:** each dependency is pinned to the version tested (with an upper major bound). pytest moved to `requirements-dev.txt`.
- **README:** rewritten around one question, the data, the split, baselines, measured results, and limitations.

### Added
- `src/config.py`: pipeline defaults in one place.
- `src/evaluation.py`: RMSE, MAE, directional accuracy, predicted-up share, and three baselines (yesterday's return, 20-day moving average, training mean return). Every baseline uses only data available before the day it forecasts.
- `outputs/forecast_results.csv` with the forecast comparison.
- pytest suite (15 tests): RSI and indicator no-lookahead, log-return definition, target alignment, no test-period leakage into training, baseline timing, and metric definitions.

### Results (AAPL, 2018–2024; test 2023-08-21 to 2024-12-30, 343 days)
- The LSTM does not beat the training-mean baseline on RMSE (0.01365 vs 0.01362) and does not beat always-up on directional accuracy (54.1% vs 57.1%). It predicts "up" on 86% of days.
- Long/short trading return is 20.6% (± 17.6) vs 45.4% for buy and hold.

## 2026-12-18 — Bug fixes & methodology improvements (`2b92cf2`)

### Fixed
- **Data loading (`src/data.py`):** Explicitly set `auto_adjust=True`, flatten `yfinance` MultiIndex columns (fixing a `ValueError` in `backtest.py` with `yfinance >= 0.2.50`), sort and deduplicate timestamps, and raise a clear `ValueError` on empty or malformed responses.
- **Technical indicators (`src/indicators.py`):** Avoid mutating caller DataFrames, switch RSI from SMA to Wilder's exponential smoothing, and handle flat/zero-loss windows (`RSI = 50.0` flat, `100.0` strictly rising) instead of producing `NaN`s that silently dropped rows.
- **Data leakage & unused features (`src/model.py`):** Added a chronological train/test split (`train_ratio=0.8`), fit `MinMaxScaler` strictly on the training split, switched to multivariate LSTM inputs using all engineered indicators (`Close`, `RSI`, `MACD`, `MACD_SIGNAL`, `SMA_20`, `SMA_50`), predicted strictly out-of-sample, and stored `Prev_Close` for accurate day-1 alignment.
- **Model training & Keras 3 compatibility (`src/model.py`):** Replaced deprecated `input_shape=` on `LSTM` with `Input(...)`, added `Dropout(0.2)`, `EarlyStopping` on chronological `validation_split=0.1`, deterministic seeds, and input-length validation.
- **Trading signal timing (`src/backtest.py`):** Fixed the misaligned signal that previously compared `Predicted_Close[t]` against `Close[t]` and shifted by 1 day (trading yesterday's prediction error). It now compares `Predicted_Close[t]` against `Prev_Close[t]` (`Close[t-1]`) and earns the return from `t-1` to `t` with no lookahead bias.
- **Metrics edge cases (`src/metrics.py`):** Guarded empty, 1-row, and zero-variance equity curves so Sharpe returns `0.0` instead of `NaN`.
- **Plot output path (`src/plotting.py`):** Resolved `outputs/` relative to the repository root and auto-created it so plotting works regardless of current working directory; removed the unused `preds` parameter.
- **Module invocation (`src/main.py`):** Added relative/sibling import fallback so both `python src/main.py` and `python -m src.main` work.

### Added
- Proportional transaction costs in backtesting (`--cost-bps`, default `5.0`) and a Buy & Hold benchmark curve overlaid in `outputs/strategy_equity_curve.png` and printed in console metrics.
- CLI flags `--seq-length` (`60`), `--train-ratio` (`0.8`), `--epochs` (`25`), and `--cost-bps` (`5.0`).
- Minimum compatible version bounds in `requirements.txt` and a `.gitignore` covering `__pycache__/`, `.venv/`, and generated `outputs/*.png`.
