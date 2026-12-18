"""Walk-forward evaluation.

For each test year, the LSTM is trained only on data from before that year
(an expanding window), then tested on that year. Every test year is a fresh
out-of-sample period, so the results don't depend on one market regime.

Run with:  python src/walk_forward.py
"""

import argparse

import numpy as np
import pandas as pd

try:
    from .backtest import backtest_strategy
    from .config import (
        COST_BPS,
        DEFAULT_END,
        DEFAULT_START,
        DEFAULT_TICKERS,
        EPOCHS,
        SEEDS,
        SEQ_LENGTH,
    )
    from .data import load_price_data
    from .evaluation import baseline_return_forecasts, forecast_metrics, summarize_runs, up_day_share
    from .indicators import add_indicators
    from .metrics import compute_metrics
    from .model import train_lstm_and_predict
    from .plotting import OUTPUT_DIR
except ImportError:
    from backtest import backtest_strategy
    from config import (
        COST_BPS,
        DEFAULT_END,
        DEFAULT_START,
        DEFAULT_TICKERS,
        EPOCHS,
        SEEDS,
        SEQ_LENGTH,
    )
    from data import load_price_data
    from evaluation import baseline_return_forecasts, forecast_metrics, summarize_runs, up_day_share
    from indicators import add_indicators
    from metrics import compute_metrics
    from model import train_lstm_and_predict
    from plotting import OUTPUT_DIR

DEFAULT_YEARS = (2021, 2022, 2023, 2024)


def year_folds(index: pd.DatetimeIndex, years) -> list:
    """Return (year, start, end) row positions for each test year.

    Test rows are index[start:end]. Every row before `start` is training data.
    """
    years_arr = np.asarray(index.year)
    folds = []
    for year in years:
        positions = np.flatnonzero(years_arr == year)
        if len(positions) == 0:
            continue
        start = int(positions[0])
        later = np.flatnonzero(years_arr > year)
        end = int(later[0]) if len(later) else len(index)
        folds.append((year, start, end))
    return folds


def evaluate_fold(df, year, start, end, args) -> dict:
    """Train on rows before `start`, then score the rows from `start` to `end`."""
    lstm_forecast_runs, lstm_trading_runs = [], []
    first_test_df = first_benchmark = None
    for seed in args.seeds:
        test_df, _ = train_lstm_and_predict(
            df,
            seq_length=args.seq_length,
            epochs=args.epochs,
            seed=seed,
            split_idx=start,
            test_end=end,
        )
        lstm_forecast_runs.append(
            forecast_metrics(test_df["Log_Return"].values, test_df["Predicted_Return"].values)
        )
        equity_curve, benchmark_curve = backtest_strategy(
            test_df, transaction_cost_bps=args.cost_bps
        )
        lstm_trading_runs.append(compute_metrics(equity_curve))
        if first_test_df is None:
            first_test_df, first_benchmark = test_df, benchmark_curve

    actual = first_test_df["Log_Return"].values
    baselines = baseline_return_forecasts(df, start, test_end=end)
    lstm = summarize_runs(lstm_forecast_runs)
    trading = summarize_runs(lstm_trading_runs)
    benchmark = compute_metrics(first_benchmark)
    mean_baseline = forecast_metrics(actual, baselines["Training mean return"])
    up = up_day_share(actual)
    lstm_roi = trading["ROI"][0]

    return {
        "Test_Year": year,
        "Train_Days": start,
        "Test_Days": len(first_test_df),
        "Up_Day_Share": up,
        "LSTM_RMSE": lstm["RMSE"][0],
        "TrainMean_RMSE": mean_baseline["RMSE"],
        "LSTM_Directional_Acc": lstm["Directional_Accuracy"][0],
        "LSTM_Directional_Acc_Std": lstm["Directional_Accuracy"][1],
        "LSTM_Predicted_Up_Share": lstm["Predicted_Up_Share"][0],
        "LSTM_ROI": lstm_roi,
        "BuyHold_ROI": benchmark["ROI"],
        "LSTM_Sharpe": trading["Sharpe"][0],
        "BuyHold_Sharpe": benchmark["Sharpe"],
        "LSTM_Beats_MeanRMSE": bool(lstm["RMSE"][0] < mean_baseline["RMSE"]),
        "LSTM_Beats_AlwaysUp": bool(lstm["Directional_Accuracy"][0] > up),
        "LSTM_Beats_BuyHold": bool(lstm_roi > benchmark["ROI"]),
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Walk-forward evaluation of the LSTM forecaster")
    parser.add_argument("--tickers", type=str, nargs="+", default=list(DEFAULT_TICKERS))
    parser.add_argument("--years", type=int, nargs="+", default=list(DEFAULT_YEARS),
                        help="Test years. Each year is trained on all earlier data.")
    parser.add_argument("--start", type=str, default=DEFAULT_START)
    parser.add_argument("--end", type=str, default=DEFAULT_END)
    parser.add_argument("--seq-length", type=int, default=SEQ_LENGTH)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--cost-bps", type=float, default=COST_BPS)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    return parser.parse_args()


def print_summary(results: pd.DataFrame) -> None:
    n = len(results)
    print(f"\nWalk-forward summary: {n} ticker-year tests")
    print(f"  LSTM RMSE below training-mean baseline: {int(results['LSTM_Beats_MeanRMSE'].sum())}/{n}")
    print(f"  LSTM directional accuracy above always-up: {int(results['LSTM_Beats_AlwaysUp'].sum())}/{n}")
    print(f"  LSTM ROI above buy & hold: {int(results['LSTM_Beats_BuyHold'].sum())}/{n}")
    print(
        f"  Median directional accuracy: LSTM {results['LSTM_Directional_Acc'].median():.4f}, "
        f"always-up {results['Up_Day_Share'].median():.4f}"
    )
    print(
        f"  Median ROI: LSTM {results['LSTM_ROI'].median():.4f}, "
        f"buy & hold {results['BuyHold_ROI'].median():.4f}"
    )

    print("\nBy test year")
    by_year = results.groupby("Test_Year").agg(
        Tests=("Ticker", "size"),
        RMSE_beats_mean=("LSTM_Beats_MeanRMSE", "sum"),
        DA_beats_always_up=("LSTM_Beats_AlwaysUp", "sum"),
        ROI_beats_buy_hold=("LSTM_Beats_BuyHold", "sum"),
        Median_LSTM_DA=("LSTM_Directional_Acc", "median"),
        Median_Always_Up=("Up_Day_Share", "median"),
    )
    print(by_year.round(4).to_string())


def main():
    args = parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rows, skipped = [], []
    for ticker in args.tickers:
        print(f"\n=== {ticker} ===", flush=True)
        try:
            df = add_indicators(load_price_data(ticker, args.start, args.end))
        except ValueError as exc:
            print(f"Skipped {ticker}: {exc}")
            skipped.append((ticker, str(exc)))
            continue

        for year, start, end in year_folds(df.index, args.years):
            print(f"  test {year}: train rows={start}, test rows={end - start}", flush=True)
            try:
                row = evaluate_fold(df, year, start, end, args)
            except ValueError as exc:  # e.g. too little training data for this year
                print(f"  skipped {year}: {exc}")
                skipped.append((f"{ticker} {year}", str(exc)))
                continue
            rows.append({"Ticker": ticker, **row})

    if not rows:
        raise SystemExit("No walk-forward tests could be evaluated.")

    results = pd.DataFrame(rows)
    results.to_csv(OUTPUT_DIR / "walk_forward_results.csv", index=False)
    print_summary(results)

    if skipped:
        print("\nSkipped:")
        for name, reason in skipped:
            print(f"  {name}: {reason}")


if __name__ == "__main__":
    main()
