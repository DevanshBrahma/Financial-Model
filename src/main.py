import argparse

try:
    from .backtest import backtest_strategy
    from .data import load_price_data
    from .indicators import add_indicators
    from .metrics import compute_metrics
    from .model import train_lstm_and_predict
    from .plotting import plot_drawdown, plot_equity_curve, plot_predictions
except ImportError:
    from backtest import backtest_strategy
    from data import load_price_data
    from indicators import add_indicators
    from metrics import compute_metrics
    from model import train_lstm_and_predict
    from plotting import plot_drawdown, plot_equity_curve, plot_predictions


def main():
    parser = argparse.ArgumentParser(description="ML Trading Model")
    parser.add_argument("--ticker", type=str, default="AAPL")
    parser.add_argument("--start", type=str, default="2018-01-01")
    parser.add_argument("--end", type=str, default="2024-12-31")
    parser.add_argument("--seq-length", type=int, default=60)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--cost-bps", type=float, default=5.0)
    args = parser.parse_args()

    # 1) Load data
    df = load_price_data(args.ticker, args.start, args.end)

    # 2) Add indicators
    df = add_indicators(df)

    # 3) Train LSTM on training split + predict out-of-sample
    test_df, _ = train_lstm_and_predict(
        df,
        seq_length=args.seq_length,
        train_ratio=args.train_ratio,
        epochs=args.epochs,
    )

    # 4) Backtest strategy vs Buy & Hold benchmark
    equity_curve, benchmark_curve = backtest_strategy(
        test_df, transaction_cost_bps=args.cost_bps
    )

    # 5) Metrics
    strategy_metrics = compute_metrics(equity_curve)
    benchmark_metrics = compute_metrics(benchmark_curve)

    print(
        f"\nOut-of-Sample Period: {test_df.index[0].date()} to {test_df.index[-1].date()} "
        f"({len(test_df)} trading days, cost={args.cost_bps} bps)"
    )
    print("\nStrategy Performance Metrics")
    for k, v in strategy_metrics.items():
        print(f"{k}: {v:.4f}")

    print("\nBuy & Hold Benchmark Metrics")
    for k, v in benchmark_metrics.items():
        print(f"{k}: {v:.4f}")

    # 6) Plots
    plot_predictions(test_df)
    plot_equity_curve(equity_curve, benchmark_curve)
    plot_drawdown(equity_curve)


if __name__ == "__main__":
    main()

