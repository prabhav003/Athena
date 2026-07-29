from pathlib import Path

import pandas as pd
import yfinance as yf

DATA_DIR = Path("data/raw")
DATA_DIR.mkdir(parents=True, exist_ok=True)

FILE_PATH = DATA_DIR / "reliance.parquet"

TICKER = "RELIANCE.NS"
START = "2010-01-01"
END = None

print(f"Downloading {TICKER}...")

df = yf.download(
    TICKER,
    start=START,
    end=END,
    auto_adjust=True,
    progress=True,
)

if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)

print(df.head())
print(df.tail())

df.to_parquet(FILE_PATH)

print(f"\nDataset saved successfully at: {FILE_PATH}")