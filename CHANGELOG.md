# Changelog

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
