# Next-Day Return Forecasting with an LSTM

**Question:** Can an LSTM trained on past prices and technical indicators forecast the next trading day's log return for AAPL better than simple baselines?

**Short answer (2018–2024 data):** Not in this experiment. The LSTM roughly matches a constant "average return" forecast, predicts direction no better than always saying "up," and earns less than buy and hold. The code, tests, and evaluation are the main output of this project.

## Data
- **Source:** daily OHLCV from Yahoo Finance via `yfinance` (auto-adjusted prices, so dividends and splits are included).
- **Ticker and range:** AAPL, 2018-01-01 to 2024-12-31.
- **Size:** 1,760 trading days downloaded; 1,711 remain after indicator warm-up (the 50-day moving average needs 49 days of history).
- **Split (chronological, no shuffling):**
  - Train: 1,368 days, 2018-03-14 to 2023-08-18
  - Test (out-of-sample): 343 days, 2023-08-21 to 2024-12-30

## Approach
1. **Features (per day):** Close, Wilder's RSI (14), MACD and MACD signal, SMA 20, SMA 50.
2. **Target:** next-day log return, `log(Close[t] / Close[t-1])`. Returns are close to stationary, unlike price levels, which are close to a random walk.
3. **Input window:** the previous 60 days of features. The window for day `t` ends on day `t-1`, so the model never sees the day it predicts.
4. **Model:** two LSTM layers (50 units each, dropout 0.2), Adam, MSE loss, early stopping on the last 10% of the training split. Trained for up to 25 epochs.
5. **Scaling:** features with `MinMaxScaler`, target with `StandardScaler`. Both are fit on the training split only.
6. **Seeds:** trained three times (seeds 42, 43, 44) and reported as mean ± std.
7. **Baselines**, each using only data available before the day it forecasts:
   - *Yesterday's return:* forecast today's return as yesterday's return.
   - *Moving average (20d):* forecast tomorrow's close as the 20-day average, then convert to a log return.
   - *Training mean return:* forecast every day as the average return over the training split.
8. **Trading check:** a long/short strategy (long if the forecast is above the previous close, short otherwise) with 5 bps cost per unit of position change, compared with buy and hold.

## Results (out-of-sample, 343 days)

Forecast quality. The share of up days in the test period is **57.1%**, so always predicting "up" scores 57.1% directional accuracy.

| Model | RMSE | MAE | Directional accuracy | Predicts "up" on |
|---|---|---|---|---|
| **LSTM** (3 seeds) | 0.01365 ± 0.00002 | 0.01011 ± 0.00004 | 54.1% ± 2.1 | 85.5% ± 10.3 of days |
| Training mean return | 0.01362 | 0.01004 | 57.1% | 100% of days |
| Yesterday's return | 0.01856 | 0.01400 | 52.5% | 57.4% of days |
| Moving average (20d) | 0.03755 | 0.03086 | 46.4% | 42.0% of days |

Trading (LSTM: mean ± std over 3 seeds; 5 bps costs):

| Strategy | ROI | Sharpe | Max drawdown |
|---|---|---|---|
| **LSTM long/short** | 20.6% ± 17.6 | 0.72 ± 0.45 | −21.6% ± 3.6 |
| Buy & hold | 45.4% | 1.35 | −16.6% |

Full output is in [`outputs/forecast_results.csv`](outputs/forecast_results.csv).

![Predicted vs actual close](outputs/price_predictions.png)
![Strategy equity curve vs buy and hold](outputs/strategy_equity_curve.png)

### What the results show
- **The LSTM does not beat the training-mean baseline.** RMSE is 0.01365 against 0.01362, which is a tie within noise.
- **Its directional accuracy is below the always-up rate.** It predicts "up" on 86% of days, so it appears to have learned AAPL's average upward drift from the training period. That bias costs it accuracy (54% vs 57%) rather than adding skill.
- **The trading strategy loses to buy and hold.** The gap widens from mid-2024, when the stock rallied and the strategy stayed around its earlier level (see the equity curve).
- **The test is small.** 343 days gives a standard error of about ±2.7 percentage points on directional accuracy, so the gap between 54% and 57% is not statistically meaningful. The point is that the LSTM shows no skill beyond the base rate.

## Project structure
```
src/
  config.py        defaults for ticker, dates, model, costs, seeds
  data.py          yfinance download and validation
  indicators.py    RSI, MACD, moving averages, next-day log return
  model.py         sequences, chronological split, scaling, LSTM training
  evaluation.py    RMSE, MAE, directional accuracy, baselines
  backtest.py      long/short backtest with transaction costs
  metrics.py       ROI, Sharpe, max drawdown
  plotting.py      saves charts to outputs/
  main.py          runs the full pipeline
tests/             pytest tests for indicators, model split, and evaluation
```

## How to run

```bash
# 1) Create a virtual environment (optional)
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# 2) Install dependencies (add requirements-dev.txt to run tests)
pip install -r requirements-dev.txt

# 3) Run the pipeline (about 40 seconds on a CPU in testing)
python src/main.py

# Optional flags
python src/main.py --ticker MSFT --start 2015-01-01 --end 2024-12-31 --seeds 42 43 44 --epochs 25

# 4) Run the tests
python -m pytest
```

Outputs written to `outputs/`: `forecast_results.csv`, `price_predictions.png`, `strategy_equity_curve.png`, `strategy_drawdown.png`.

## Limitations
- **One stock and one test window.** Results for AAPL in 2023–2024 don't generalise to other stocks or periods. Walk-forward evaluation over several tickers is the obvious next step.
- **Small test set.** 343 days is about 1.4 years, so directional accuracy is noisy.
- **No transaction-level detail.** The backtest assumes fills at the close, with no slippage or market impact. The 5 bps cost is an assumption.
- **TensorFlow is not fully deterministic.** Seeds reduce but don't eliminate run-to-run variation.
- **Public data only.** Yahoo Finance data can change or be revised, and this project doesn't use fundamentals, news, or order-book data.

See [CHANGELOG.md](CHANGELOG.md) for the history of changes.

---

**Disclaimer:** This project is for educational and research purposes only. It is not financial advice, and it makes no claim that any strategy is profitable.
