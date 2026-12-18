# Next-Day Return Forecasting with an LSTM

**Question:** Can an LSTM trained on past prices and technical indicators forecast the next trading day's log return better than simple baselines?

**Short answer (13 US large-cap stocks, walk-forward over 2021–2024):** Not in this experiment. Across 52 ticker-year tests, the LSTM's directional accuracy averaged 50.0%, which is coin-flip territory. It beat "always up" in 13 of 52 tests and beat buy and hold on return in 15 of 52. Its RMSE was slightly worse than predicting the training-mean return on average. The code, tests, and evaluation are the main output of this project.

## Data
- **Source:** daily OHLCV from Yahoo Finance via `yfinance` (auto-adjusted prices, so dividends and splits are included).
- **Tickers:** AAPL, MSFT, GOOGL, AMZN, NVDA (technology); JPM, BAC (banks); XOM, CVX (energy); JNJ, KO, PG, WMT (health, staples, retail).
- **Range:** 2018-01-01 to 2024-12-31. AAPL has 1,760 trading days downloaded and 1,711 after indicator warm-up (the 50-day moving average needs 49 days of history).
- **Split (chronological, no shuffling), same dates for every ticker:**
  - Main run: train on the first 80% of usable days (AAPL: 1,368 days, 2018-03-14 to 2023-08-18), test on the last 20% (AAPL: 343 days, 2023-08-21 to 2024-12-30)
  - Walk-forward run: for each test year 2021–2024, train on all earlier days (for example, 2021 uses 2018 to 2020), then test on that year

## Approach
1. **Features (per day):** Close, Wilder's RSI (14), MACD and MACD signal, SMA 20, SMA 50.
2. **Target:** next-day log return, `log(Close[t] / Close[t-1])`. Returns are close to stationary, unlike price levels, which are close to a random walk.
3. **Input window:** the previous 60 days of features. The window for day `t` ends on day `t-1`, so the model never sees the day it predicts.
4. **Model:** two LSTM layers (50 units each, dropout 0.2), Adam, MSE loss, early stopping on the last 10% of the training split. Trained for up to 25 epochs.
5. **Scaling:** features with `MinMaxScaler`, target with `StandardScaler`. Both are fit on the training split only.
6. **Seeds and determinism:** trained three times per ticker (seeds 42, 43, 44) and reported as mean ± std. TensorFlow's deterministic-ops mode is on, so repeated runs give identical numbers.
7. **Baselines**, each using only data available before the day it forecasts:
   - *Yesterday's return:* forecast today's return as yesterday's return.
   - *Moving average (20d):* forecast tomorrow's close as the 20-day average, then convert to a log return.
   - *Training mean return:* forecast every day as the average return over the training split.
8. **Trading check:** a long/short strategy (long if the forecast is above the previous close, short otherwise) with 5 bps cost per unit of position change, compared with buy and hold.

## Walk-forward results (4 test years, 13 tickers)

For each test year, the model is trained only on earlier data (an expanding window), then tested on that year (about 250 trading days). This gives 52 out-of-sample ticker-year tests.

Run with `python src/walk_forward.py`. Full table: [`outputs/walk_forward_results.csv`](outputs/walk_forward_results.csv).

| Test year | Tests | LSTM RMSE below train-mean | LSTM DA above always-up | LSTM ROI above buy & hold | Median LSTM DA | Median always-up |
|---|---|---|---|---|---|---|
| 2021 | 13 | 3 | 1 | 2 | 49.2% | 53.6% |
| 2022 | 13 | 4 | 7 | 7 | 48.9% | 48.6% |
| 2023 | 13 | 6 | 4 | 5 | 50.4% | 54.4% |
| 2024 | 13 | 7 | 1 | 1 | 51.5% | 55.0% |
| **All** | **52** | **20 (38%)** | **13 (25%)** | **15 (29%)** | **50.0%** | **53.3%** |

What these counts mean (one-sided binomial test against a 50/50 chance):
- **Directional accuracy:** the LSTM beat always-up in 13 of 52 tests (p ≈ 0.0002 that it's this low by chance). On average its up/down calls were right 50.0% of the time, against 52.8% for always-up. It doesn't show skill at predicting direction.
- **RMSE:** 20 of 52 beat the training-mean forecast (p ≈ 0.06). The LSTM is slightly worse on average (0.01652 vs 0.01636).
- **Return vs buy and hold:** 15 of 52 (p ≈ 0.002). The strategy underperforms buy and hold in most ticker-years.
- **Why always-up wins most years:** the stocks rose in most test years (median share of up days 53–55%), and an always-up rule captures that. A model that mostly predicts "up" does similarly. In 2022, a down year, the LSTM's "down" calls helped it beat always-up in 7 of 13 tests. That result reflects the market's direction in that year, not forecasting skill.

## Results across 13 tickers (out-of-sample 2023-08-21 to 2024-12-30, 343 days each)

This is the single-window comparison from earlier. The walk-forward results above are the more reliable test.

| Ticker | Up-day share | LSTM RMSE | Training-mean RMSE | LSTM directional acc. | LSTM predicts "up" | LSTM ROI | Buy & hold ROI |
|---|---|---|---|---|---|---|---|
| AAPL | 57.1% | 0.01365 | 0.01362 | 53.9% | 89.6% | 29.4% | 45.4% |
| MSFT | 56.3% | 0.01264 | 0.01263 | 56.6% | 93.3% | 40.6% | 35.5% |
| GOOGL | 58.6% | 0.01753 | 0.01750 | 50.7% | 46.5% | 17.5% | 50.6% |
| AMZN | 53.1% | 0.01798 | 0.01791 | 49.7% | 20.8% | −22.3% | 66.1% |
| NVDA | 56.6% | 0.03111 | 0.03036 | 43.7% | 6.7% | −71.6% | 217.7% |
| JPM | 57.7% | 0.01361 | 0.01351 | 44.5% | 17.0% | −30.3% | 65.7% |
| BAC | 50.7% | 0.01498 | 0.01483 | 48.9% | 5.2% | −34.3% | 57.2% |
| XOM | 49.0% | 0.01269 | 0.01267 | 49.5% | 88.8% | −1.2% | 0.3% |
| CVX | 53.9% | 0.01273 | 0.01275 | 50.6% | 39.9% | 8.7% | −6.3% |
| JNJ | 52.5% | 0.00948 | 0.00947 | 52.3% | 94.8% | −9.8% | −13.0% |
| KO | 52.5% | 0.00852 | 0.00851 | 51.4% | 62.6% | −0.3% | 6.6% |
| PG | 53.6% | 0.00954 | 0.00942 | 46.4% | 0.0% | −14.2% | 13.0% |
| WMT | 58.0% | 0.01187 | 0.01135 | 42.0% | 0.0% | −45.3% | 74.8% |

Summary across the 13 tickers:
- LSTM RMSE below the training-mean baseline: **1 of 13**.
- LSTM directional accuracy above always-up: **2 of 13** (MSFT, XOM).
- LSTM ROI above buy and hold: **3 of 13** (MSFT, CVX, JNJ).
- Median directional accuracy: LSTM 49.7%, always-up 53.9%.
- Median ROI: LSTM −9.8%, buy and hold 45.4%.

Full numbers: [`outputs/summary_by_ticker.csv`](outputs/summary_by_ticker.csv), with one forecast table per ticker in `outputs/forecast_results_<TICKER>.csv`.

### AAPL detail (3 seeds, mean ± std)

| Model | RMSE | Directional accuracy | Predicts "up" on |
|---|---|---|---|
| **LSTM** | 0.01365 ± 0.00001 | 53.9% ± 1.3 | 89.6% ± 5.3 of days |
| Training mean return | 0.01362 | 57.1% | 100% of days |
| Yesterday's return | 0.01856 | 52.5% | 57.4% of days |
| Moving average (20d) | 0.03755 | 46.4% | 42.0% of days |

Trading (5 bps costs): LSTM long/short ROI 29.4% ± 16.2, Sharpe 0.96. Buy and hold ROI 45.4%, Sharpe 1.35.

![Predicted vs actual close](outputs/price_predictions.png)
![Strategy equity curve vs buy and hold](outputs/strategy_equity_curve.png)

### What the results show
- **The LSTM generally doesn't beat simple baselines.** For most tickers, its RMSE is the same as predicting the training-mean return.
- **Its directional accuracy is usually below the always-up rate.** On the tickers where it predicts "up" most of the time (MSFT, JNJ, XOM, AAPL), it appears to have learned a constant upward bias from the training period, which doesn't match the test-period direction for every stock. Where it predicts "down" most of the time (NVDA, BAC, JPM, WMT, PG), it ends up below 50% accuracy.
- **Some runs collapse to a constant answer.** For PG and WMT, the LSTM predicts "down" on every day with zero spread across seeds. Its accuracy is then just the share of down days.
- **Small wins are not evidence of skill.** On 343 days, directional accuracy has a standard error of about ±2.7 percentage points. The two tickers where the LSTM beats always-up (MSFT, XOM) are within that noise.
- **Trading results mostly lose to buy and hold.** The strategy wins on only 3 tickers. Buy and hold made money on 11 of the 13 stocks over the test period, so the strategy was mostly trying to beat a rising market.

## Project structure
```
src/
  config.py        defaults for tickers, dates, model, costs, seeds
  data.py          yfinance download and validation
  indicators.py    RSI, MACD, moving averages, next-day log return
  model.py         sequences, chronological split, scaling, LSTM training
  evaluation.py    RMSE, MAE, directional accuracy, baselines
  backtest.py      long/short backtest with transaction costs
  metrics.py       ROI, Sharpe, max drawdown
  plotting.py      saves charts to outputs/ (single-ticker runs)
  main.py          runs the pipeline for one or more tickers (fixed split)
  walk_forward.py  one test year at a time, each trained on earlier data only
tests/             pytest tests for indicators, model split, evaluation, and walk-forward folds
```

## How to run

```bash
# 1) Create a virtual environment (optional)
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# 2) Install dependencies (add requirements-dev.txt to run tests)
pip install -r requirements-dev.txt

# 3) Run the pipeline on the default 13 tickers (about 9 minutes on a CPU)
python src/main.py

# One ticker: full report plus charts (about 40 seconds)
python src/main.py --tickers AAPL

# Custom tickers and dates
python src/main.py --tickers MSFT GOOGL --start 2015-01-01 --end 2024-12-31

# Walk-forward evaluation: one model per test year, trained on earlier data only
# (about 40 minutes for 13 tickers)
python src/walk_forward.py

# 4) Run the tests
python -m pytest
```

Outputs written to `outputs/`:
- Multi-ticker runs: `summary_by_ticker.csv` and `forecast_results_<TICKER>.csv`.
- Single-ticker runs: `forecast_results.csv`, `price_predictions.png`, `strategy_equity_curve.png`, `strategy_drawdown.png`.

## Limitations
- **Four test years.** Walk-forward covers 2021–2024. It doesn't include earlier years or crash periods such as 2020, so the results don't cover every market regime.
- **Tests aren't independent.** Ticker-years overlap in time (stocks move together, and each year's training data includes earlier test years), so the p-values are approximate.
- **Small test set.** 343 days is about 1.4 years, so directional accuracy is noisy.
- **Large-cap US stocks only.** The 13 tickers are all large caps, so the results don't tell us about smaller stocks, other markets, or other asset classes.
- **No transaction-level detail.** The backtest assumes fills at the close, with no slippage or market impact. The 5 bps cost is an assumption.
- **Reproducibility depends on TensorFlow settings.** Before deterministic-ops mode was turned on, identical AAPL runs gave different LSTM results (ROI from 6% to 21%). The numbers above are from the deterministic version. Changing TensorFlow versions or hardware may still change them.
- **Public data only.** Yahoo Finance data can change or be revised, and this project doesn't use fundamentals, news, or order-book data.

See [CHANGELOG.md](CHANGELOG.md) for the history of changes.

---

**Disclaimer:** This project is for educational and research purposes only. It is not financial advice, and it makes no claim that any strategy is profitable.
