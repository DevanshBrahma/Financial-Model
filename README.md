# Financial ML Trading Model

An end-to-end **finance + CS** project that combines:
- **LSTM price prediction**
- **Technical indicators** (RSI, MACD, Moving Averages)
- **Backtesting** with performance metrics (ROI, Sharpe, Max Drawdown)
- **Plots** for model and strategy performance


## Features
- Download historical stock data using `yfinance` (handles MultiIndex columns and validates output)
- Engineer technical indicators (Wilder's RSI, MACD, SMA 20/50) as multivariate LSTM features
- Train an LSTM model strictly on the chronological training split with train-only scaling and early stopping
- Generate out-of-sample next-day directional trading signals without lookahead bias
- Backtest strategy with proportional transaction costs against a Buy & Hold benchmark
- Compute performance metrics (ROI, Sharpe ratio with 0% risk-free rate, Max Drawdown)
- Save plots to `outputs/` regardless of working directory

## Quick Start

```bash
# 1) Create virtual environment (optional)
python -m venv .venv
source .venv/bin/activate  # on Windows: .venv\Scripts\activate

# 2) Install dependencies
pip install -r requirements.txt

# 3) Run the pipeline
python src/main.py --ticker AAPL --start 2018-01-01 --end 2024-12-31
```

Optional CLI flags: `--seq-length` (default `60`), `--train-ratio` (default `0.8`), `--epochs` (default `25`), `--cost-bps` (default `5.0`).
You can also invoke it as a module: `python -m src.main`.

## Outputs
- `outputs/price_predictions.png`
- `outputs/strategy_equity_curve.png`
- `outputs/strategy_drawdown.png`

See [CHANGELOG.md](CHANGELOG.md) for a summary of recent fixes and changes.

---

**Disclaimer:** This project is for educational purposes only and not financial advice.
