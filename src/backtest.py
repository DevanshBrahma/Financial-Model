import numpy as np


def backtest_strategy(df, transaction_cost_bps: float = 5.0):
    """Backtest next-day directional signals without lookahead bias.

    Predicted_Close[t] is produced using information available through t-1,
    so we compare it against Prev_Close[t] (Close[t-1]) and earn the return
    from t-1 to t, minus proportional transaction costs on position changes.
    """
    required = {"Close", "Predicted_Close"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns for backtest: {sorted(missing)}")

    df = df.copy()
    prev_close = df["Prev_Close"] if "Prev_Close" in df.columns else df["Close"].shift(1)

    valid = prev_close.notna() & (prev_close != 0) & df["Predicted_Close"].notna()
    signal = np.where(df["Predicted_Close"] > prev_close, 1, -1)
    df["Signal"] = np.where(valid, signal, 0)

    df["Returns"] = np.where(valid, (df["Close"] - prev_close) / prev_close, 0.0)

    turnover = df["Signal"].diff().abs().fillna(df["Signal"].abs())
    cost = turnover * (transaction_cost_bps / 10000.0)

    df["Strategy_Returns"] = df["Signal"] * df["Returns"] - cost
    df["Equity_Curve"] = (1 + df["Strategy_Returns"]).cumprod()
    df["Buy_Hold_Curve"] = (1 + df["Returns"]).cumprod()

    return df["Equity_Curve"], df["Buy_Hold_Curve"]

