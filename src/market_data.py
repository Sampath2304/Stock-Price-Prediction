import yfinance as yf
import pandas as pd

def load_market_data(ticker: str, period: str = "5y") -> pd.DataFrame:
    data = yf.download(ticker, period=period, auto_adjust=True, progress=False, threads=False)
    if data is None or data.empty:
        raise ValueError("No data returned. Verify the ticker and try another historical period.")
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    required = ["Open", "High", "Low", "Close", "Volume"]
    missing = [c for c in required if c not in data.columns]
    if missing:
        raise ValueError(f"Market data is missing columns: {missing}")
    data = data[required].copy()
    data.index = pd.to_datetime(data.index)
    data = data[~data.index.duplicated(keep="last")].sort_index().dropna()
    data = data[(data["Close"] > 0) & (data["Volume"] >= 0)]
    if len(data) < 100:
        raise ValueError("Fewer than 100 valid trading sessions were received.")
    return data
