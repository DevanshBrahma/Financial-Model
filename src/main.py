import argparse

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
        TRAIN_RATIO,
    )
    from .data import load_price_data
    from .evaluation import (
        baseline_return_forecasts,
        forecast_metrics,
        summarize_runs,
        up_day_share,
    )
    from .indicators import add_indicators
    from .metrics import compute_metrics
    from .model import train_lstm_and_predict
    from .plotting import OUTPUT_DIR, plot_drawdown, plot_equity_curve, plot_predictions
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
        TRAIN_RATIO,
    )
    from data import load_price_data
    from evaluation import (
        baseline_return_forecasts,
        forecast_metrics,
        summarize_runs,
        up_day_share,
    )
    from indicators import add_indicators
    from metrics import compute_metrics
    from model import train_lstm_and_predict
    from plotting import OUTPUT_DIR, plot_drawdown, plot_equity_curve, plot_predictions

FORECAST_KEYS = ("RMSE", "MAE", "Directional_Accuracy", "Predicted_Up_Share")


def parse_args():
    parser = argparse.ArgumentParser(description="Next-day return forecasting with an LSTM")
    parser.add_argument(
        "--tickers", type=str, nargs="+", default=list(DEFAULT_TICKERS),
        help="One or more tickers. A single ticker also saves charts.",
    )
    parser.add_argument("--start", type=str, default=DEFAULT_START)
    parser.add_argument("--end", type=str, default=DEFAULT_END)
    parser.add_argument("--seq-length", type=int, default=SEQ_LENGTH)
    parser.add_argument("--train-ratio", type=float, default=TRAIN_RATIO)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--cost-bps", type=float, default=COST_BPS)
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=list(SEEDS),
        help="Random seeds; the LSTM is trained once per seed and results are averaged.",
    )
    return parser.parse_args()


def build_results_table(lstm_runs, baselines, actual):
    """One row per model. The LSTM row is mean and std across seeds."""
    rows = []
    summary = summarize_runs(lstm_runs)
    rows.append(
        {
            "Model": "LSTM",
            **{f"{k}_mean": summary[k][0] for k in FORECAST_KEYS},
            **{f"{k}_std": summary[k][1] for k in FORECAST_KEYS},
        }
    )
    for name, predicted in baselines.items():
        m = forecast_metrics(actual, predicted)
        rows.append(
            {
                "Model": name,
                **{f"{k}_mean": m[k] for k in FORECAST_KEYS},
                **{f"{k}_std": 0.0 for k in FORECAST_KEYS},
            }
        )
    return pd.DataFrame(rows)


def evaluate_ticker(ticker, args):
    """Train, forecast, and backtest one ticker. Returns everything needed for reporting."""
    # 1) Load data and add indicators (the Log_Return target is included)
    df = add_indicators(load_price_data(ticker, args.start, args.end))

    # 2) Train the LSTM once per seed, then evaluate each run out of sample
    lstm_forecast_runs, lstm_trading_runs = [], []
    first_test_df = first_equity = first_benchmark = None
    for seed in args.seeds:
        test_df, _ = train_lstm_and_predict(
            df,
            seq_length=args.seq_length,
            train_ratio=args.train_ratio,
            epochs=args.epochs,
            seed=seed,
        )
        lstm_forecast_runs.append(
            forecast_metrics(test_df["Log_Return"].values, test_df["Predicted_Return"].values)
        )
        equity_curve, benchmark_curve = backtest_strategy(
            test_df, transaction_cost_bps=args.cost_bps
        )
        lstm_trading_runs.append(compute_metrics(equity_curve))

        if first_test_df is None:
            first_test_df, first_equity, first_benchmark = test_df, equity_curve, benchmark_curve

    # 3) Baselines on the same out-of-sample rows
    split_idx = df.index.get_loc(first_test_df.index[0])
    actual = first_test_df["Log_Return"].values
    baselines = baseline_return_forecasts(df, split_idx)

    return {
        "ticker": ticker,
        "test_df": first_test_df,
        "equity_curve": first_equity,
        "benchmark_curve": first_benchmark,
        "forecast_table": build_results_table(lstm_forecast_runs, baselines, actual),
        "trading_strategy": summarize_runs(lstm_trading_runs),
        "trading_benchmark": compute_metrics(first_benchmark),
        "up_share": up_day_share(actual),
    }


def summary_row(result):
    """One row per ticker for the cross-ticker comparison."""
    table = result["forecast_table"].set_index("Model")
    lstm = table.loc["LSTM"]
    mean_baseline = table.loc["Training mean return"]
    strategy = result["trading_strategy"]
    benchmark = result["trading_benchmark"]
    test_df = result["test_df"]
    up_share = result["up_share"]
    lstm_roi = strategy["ROI"][0]

    return {
        "Ticker": result["ticker"],
        "Test_Start": test_df.index[0].date(),
        "Test_End": test_df.index[-1].date(),
        "Test_Days": len(test_df),
        "Up_Day_Share": up_share,
        "LSTM_RMSE": lstm["RMSE_mean"],
        "TrainMean_RMSE": mean_baseline["RMSE_mean"],
        "LSTM_Directional_Acc": lstm["Directional_Accuracy_mean"],
        "LSTM_Directional_Acc_Std": lstm["Directional_Accuracy_std"],
        "LSTM_Predicted_Up_Share": lstm["Predicted_Up_Share_mean"],
        "LSTM_ROI": lstm_roi,
        "BuyHold_ROI": benchmark["ROI"],
        "LSTM_Sharpe": strategy["Sharpe"][0],
        "BuyHold_Sharpe": benchmark["Sharpe"],
        "LSTM_Beats_MeanRMSE": bool(lstm["RMSE_mean"] < mean_baseline["RMSE_mean"]),
        "LSTM_Beats_AlwaysUp": bool(lstm["Directional_Accuracy_mean"] > up_share),
        "LSTM_Beats_BuyHold": bool(lstm_roi > benchmark["ROI"]),
    }


def print_report(result, args):
    """Full single-ticker report, as before."""
    test_df = result["test_df"]
    print(
        f"\n[{result['ticker']}] Out-of-Sample Period: {test_df.index[0].date()} to {test_df.index[-1].date()} "
        f"({len(test_df)} trading days, seeds={args.seeds}, cost={args.cost_bps} bps)"
    )
    print(f"Share of up days in test period: {result['up_share']:.4f}")

    print("\nNext-day return forecasts (LSTM: mean ± std over seeds)")
    for _, row in result["forecast_table"].iterrows():
        cells = []
        for k in FORECAST_KEYS:
            if row["Model"] == "LSTM":
                cells.append(f"{k}={row[k + '_mean']:.4f} ± {row[k + '_std']:.4f}")
            else:
                cells.append(f"{k}={row[k + '_mean']:.4f}")
        print(f"  {row['Model']:<28} " + "  ".join(cells))

    print("\nStrategy Performance Metrics (LSTM: mean ± std over seeds)")
    for k, (mean, std) in result["trading_strategy"].items():
        print(f"{k}: {mean:.4f} ± {std:.4f}")

    print("\nBuy & Hold Benchmark Metrics")
    for k, v in result["trading_benchmark"].items():
        print(f"{k}: {v:.4f}")


def print_cross_ticker(summary):
    n = len(summary)
    print(f"\nAcross {n} tickers")
    print(f"  LSTM RMSE below training-mean baseline: {int(summary['LSTM_Beats_MeanRMSE'].sum())}/{n}")
    print(f"  LSTM directional accuracy above always-up: {int(summary['LSTM_Beats_AlwaysUp'].sum())}/{n}")
    print(f"  LSTM ROI above buy & hold: {int(summary['LSTM_Beats_BuyHold'].sum())}/{n}")
    print(
        f"  Median directional accuracy: LSTM {summary['LSTM_Directional_Acc'].median():.4f}, "
        f"always-up {summary['Up_Day_Share'].median():.4f}"
    )
    print(
        f"  Median ROI: LSTM {summary['LSTM_ROI'].median():.4f}, "
        f"buy & hold {summary['BuyHold_ROI'].median():.4f}"
    )


def main():
    args = parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results, failures = [], []
    for ticker in args.tickers:
        print(f"\n=== {ticker} ===", flush=True)
        try:
            results.append(evaluate_ticker(ticker, args))
        except ValueError as exc:  # e.g. no data returned for the ticker
            print(f"Skipped {ticker}: {exc}")
            failures.append((ticker, str(exc)))

    if not results:
        raise SystemExit("No tickers could be evaluated.")

    # Single ticker: full report and charts, as before
    if len(args.tickers) == 1 and len(results) == 1:
        result = results[0]
        print_report(result, args)
        result["forecast_table"].to_csv(OUTPUT_DIR / "forecast_results.csv", index=False)
        plot_predictions(result["test_df"])
        plot_equity_curve(result["equity_curve"], result["benchmark_curve"])
        plot_drawdown(result["equity_curve"])
        return

    # Multiple tickers: one forecast table per ticker, plus a summary across tickers
    for result in results:
        result["forecast_table"].to_csv(
            OUTPUT_DIR / f"forecast_results_{result['ticker']}.csv", index=False
        )
    summary = pd.DataFrame([summary_row(r) for r in results])
    summary.to_csv(OUTPUT_DIR / "summary_by_ticker.csv", index=False)

    print("\nSummary by ticker")
    print(summary.to_string(index=False))
    print_cross_ticker(summary)
    if failures:
        print("\nSkipped tickers:")
        for ticker, reason in failures:
            print(f"  {ticker}: {reason}")


if __name__ == "__main__":
    main()
