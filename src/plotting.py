from pathlib import Path

import matplotlib.pyplot as plt

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"


def _ensure_output_dir():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def plot_predictions(df):
    _ensure_output_dir()
    plt.figure(figsize=(10, 5))
    plt.plot(df.index, df["Close"], label="Actual Close")
    plt.plot(df.index, df["Predicted_Close"], label="Predicted Close")
    plt.title("LSTM Out-of-Sample Price Prediction")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "price_predictions.png")
    plt.close()


def plot_equity_curve(equity_curve, benchmark_curve=None):
    _ensure_output_dir()
    plt.figure(figsize=(10, 5))
    plt.plot(equity_curve.index, equity_curve, label="LSTM Strategy")
    if benchmark_curve is not None:
        plt.plot(benchmark_curve.index, benchmark_curve, label="Buy & Hold", linestyle="--")
    plt.title("Strategy Equity Curve (Out-of-Sample)")
    plt.xlabel("Date")
    plt.ylabel("Portfolio Value (Normalized)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "strategy_equity_curve.png")
    plt.close()


def plot_drawdown(equity_curve):
    _ensure_output_dir()
    drawdown = (equity_curve / equity_curve.cummax()) - 1
    plt.figure(figsize=(10, 5))
    plt.plot(drawdown.index, drawdown, label="Drawdown")
    plt.title("Strategy Drawdown (Out-of-Sample)")
    plt.xlabel("Date")
    plt.ylabel("Drawdown")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "strategy_drawdown.png")
    plt.close()

