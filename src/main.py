import argparse

import pandas as pd

try:
    from .backtest import backtest_strategy
    from .config import (
        COST_BPS,
        DEFAULT_END,
        DEFAULT_START,
        DEFAULT_TICKER,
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
        DEFAULT_TICKER,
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
    parser.add_argument("--ticker", type=str, default=DEFAULT_TICKER)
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


def main():
    args = parse_args()

    # 1) Load data and add indicators (the Log_Return target is included)
    df = load_price_data(args.ticker, args.start, args.end)
    df = add_indicators(df)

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

    forecast_table = build_results_table(lstm_forecast_runs, baselines, actual)
    trading_benchmark = compute_metrics(first_benchmark)
    trading_strategy = summarize_runs(lstm_trading_runs)

    # 4) Report
    print(
        f"\nOut-of-Sample Period: {first_test_df.index[0].date()} to {first_test_df.index[-1].date()} "
        f"({len(first_test_df)} trading days, seeds={args.seeds}, cost={args.cost_bps} bps)"
    )
    print(f"Share of up days in test period: {up_day_share(actual):.4f}")

    print("\nNext-day return forecasts (LSTM: mean ± std over seeds)")
    for _, row in forecast_table.iterrows():
        cells = []
        for k in FORECAST_KEYS:
            if row["Model"] == "LSTM":
                cells.append(f"{k}={row[k + '_mean']:.4f} ± {row[k + '_std']:.4f}")
            else:
                cells.append(f"{k}={row[k + '_mean']:.4f}")
        print(f"  {row['Model']:<28} " + "  ".join(cells))

    print("\nStrategy Performance Metrics (LSTM: mean ± std over seeds)")
    for k, (mean, std) in trading_strategy.items():
        print(f"{k}: {mean:.4f} ± {std:.4f}")

    print("\nBuy & Hold Benchmark Metrics")
    for k, v in trading_benchmark.items():
        print(f"{k}: {v:.4f}")

    # 5) Save results and plots
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    forecast_table.to_csv(OUTPUT_DIR / "forecast_results.csv", index=False)

    plot_predictions(first_test_df)
    plot_equity_curve(first_equity, first_benchmark)
    plot_drawdown(first_equity)


if __name__ == "__main__":
    main()
