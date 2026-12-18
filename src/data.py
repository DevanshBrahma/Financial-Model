import pandas as pd
import yfinance as yf


def load_price_data(ticker: str, start: str, end: str) -> pd.DataFrame:
    df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)

    if df is None or df.empty:
        raise ValueError(f"No price data returned for ticker '{ticker}' ({start} to {end}).")

    # yfinance >= 0.2.50 returns MultiIndex columns like ('Close', 'AAPL') by default
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    if "Close" not in df.columns:
        raise ValueError(f"Downloaded data for '{ticker}' is missing a 'Close' column.")

    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]
    df = df.dropna()

    if df.empty:
        raise ValueError(f"No valid rows remain for ticker '{ticker}' after dropping NaNs.")

    return df

