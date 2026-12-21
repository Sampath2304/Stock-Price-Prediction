
import pandas as pd

FEATURES = [
    "Price_Today",
    "Daily_Return",
    "MA_5",
    "MA_10",
    "MA_20",
    "Volatility_5",
    "Volume_Today"
]


def make_features(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy().sort_index()

    # Current adjusted stock price
    df["Price_Today"] = df["Close"]

    # Technical indicators
    df["Daily_Return"] = df["Close"].pct_change()
    df["MA_5"] = df["Close"].rolling(5).mean()
    df["MA_10"] = df["Close"].rolling(10).mean()
    df["MA_20"] = df["Close"].rolling(20).mean()

    df["Volatility_5"] = (
        df["Daily_Return"].rolling(5).std()
    )

    df["Volume_Today"] = df["Volume"]

    # Next trading day's price (training target)
    df["Target"] = df["Close"].shift(-1)

    df["Target_Date"] = pd.Series(
        df.index, index=df.index
    ).shift(-1)

    # Keep the latest row for next-day prediction.
    # Training code will separately remove rows without targets.
    return df
