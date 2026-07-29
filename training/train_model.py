from pathlib import Path

import joblib
import pandas as pd
from xgboost import XGBRegressor

DATA = Path("data/processed/features.parquet")

df = pd.read_parquet(DATA)

FEATURES = [
    "Return",
    "EMA10",
    "EMA20",
    "RSI14",
    "MACD",
    "ATR14",
    "VolumeRatio",
]

TARGET = "TargetReturn"

X = df[FEATURES]

y = df[TARGET]

split = int(len(df) * 0.8)

X_train = X.iloc[:split]
X_test = X.iloc[split:]

y_train = y.iloc[:split]
y_test = y.iloc[split:]

model = XGBRegressor(

    n_estimators=300,

    max_depth=4,

    learning_rate=0.05,

    objective="reg:squarederror",

    random_state=42

)

model.fit(

    X_train,

    y_train

)

predictions = model.predict(X_test)