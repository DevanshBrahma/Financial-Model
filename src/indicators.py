import numpy as np

FEATURE_COLS = ["Close", "RSI", "MACD", "MACD_SIGNAL", "SMA_20", "SMA_50"]


def add_rsi(df, period: int = 14):
    delta = df["Close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    # Wilder's exponential smoothing (standard RSI)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))

    # Handle flat/monotonic windows where avg_loss == 0
    rsi = rsi.where(avg_loss != 0, np.where(avg_gain == 0, 50.0, 100.0))
    rsi = rsi.where(avg_gain.notna() & avg_loss.notna(), np.nan)

    df["RSI"] = rsi
    return df


def add_macd(df, fast: int = 12, slow: int = 26, signal: int = 9):
    ema_fast = df["Close"].ewm(span=fast, adjust=False).mean()
    ema_slow = df["Close"].ewm(span=slow, adjust=False).mean()
    df["MACD"] = ema_fast - ema_slow
    df["MACD_SIGNAL"] = df["MACD"].ewm(span=signal, adjust=False).mean()
    return df


def add_moving_averages(df, windows=(20, 50)):
    for w in windows:
        df[f"SMA_{w}"] = df["Close"].rolling(window=w).mean()
    return df


def add_log_return(df):
    # Log return from the previous close to today's close.
    # The first row has no previous close, so it becomes NaN and is dropped below.
    df["Log_Return"] = np.log(df["Close"]).diff()
    return df


def add_indicators(df):
    df = df.copy()
    df = add_rsi(df)
    df = add_macd(df)
    df = add_moving_averages(df)
    df = add_log_return(df)
    df = df.dropna()
    return df

