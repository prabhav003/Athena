# 6_features.py
import sqlite3
import numpy as np
import pandas as pd

con = sqlite3.connect("nifty.db")

prices = pd.read_sql("SELECT symbol, date, adj_close FROM prices", con,
                     parse_dates=["date"])
p = prices.pivot(index="date", columns="symbol", values="adj_close")

returns = p.pct_change()

features = {
    "mom_6m":  p.pct_change(126),
    "vol_60d": returns.rolling(60).std() * np.sqrt(252),
    "dd_1y":   p / p.rolling(252).max() - 1,
}

# Turn each wide table into a long one and join them side by side
df = pd.concat({name: t.stack() for name, t in features.items()}, axis=1)
df = df.dropna().reset_index()
df["date"] = df["date"].dt.strftime("%Y-%m-%d")

df.to_sql("features", con, if_exists="replace", index=False)
print(len(df), "feature rows saved")

# Quick look: top 5 momentum stocks on the latest date
latest = df[df["date"] == df["date"].max()]
print(latest.sort_values("mom_6m", ascending=False).head(5))

con.close()