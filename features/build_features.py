from pathlib import Path

import pandas as pd
from features.indicators import FeatureBuilder

RAW_DATA_PATH = Path("data/raw/reliance.parquet")
PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = PROCESSED_DIR / "features.parquet"

df = pd.read_parquet(RAW_DATA_PATH)

builder = FeatureBuilder()
features = builder.transform(df)


PREDICTION_HORIZON = 1

features["FutureClose"] = features["Close"].shift(-PREDICTION_HORIZON)

features["TargetReturn"] = (
    features["FutureClose"] - features["Close"]
) / features["Close"]

features = features.dropna().copy()

features.to_parquet(OUTPUT_PATH, index=True)

print("\nLast 5 Rows:")
print(features.tail())

print("\nDataset Shape:", features.shape)
print(f"\nFeatures saved successfully to: {OUTPUT_PATH}")