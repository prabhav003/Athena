# 7_ic.py
import sqlite3
import pandas as pd

H = 21   # look-ahead: 21 trading days = about 1 month
con = sqlite3.connect("nifty.db")

# 1. Future return for every stock and date
prices = pd.read_sql("SELECT symbol, date, adj_close FROM prices", con,
                     parse_dates=["date"])
p = prices.pivot(index="date", columns="symbol", values="adj_close")

fwd = (p.shift(-H) / p - 1).stack().rename("fwd_ret").reset_index()
fwd["date"] = fwd["date"].dt.strftime("%Y-%m-%d")

# 2. Join with the features table
feat = pd.read_sql("SELECT * FROM features", con)
df = feat.merge(fwd, on=["symbol", "date"]).dropna()

factors = ["mom_6m", "vol_60d", "dd_1y"]

# 3. IC on each date: rank correlation between factor and future return
rows = {}
for d, g in df.groupby("date"):
    rows[d] = g[factors].corrwith(g["fwd_ret"], method="spearman")
ic = pd.DataFrame(rows).T

# 4. Summarise. Take every 21st day so the 1-month windows don't overlap.
def summary(x):
    return pd.Series({
        "mean_IC":  x.mean(),
        "std":      x.std(),
        "t_stat":   x.mean() / x.std() * len(x) ** 0.5,
        "hit_rate": (x > 0).mean(),
        "n":        len(x),
    })

print(ic.iloc[::H].apply(summary).T.round(3))

# 5. Easier to feel: top 20% of stocks minus bottom 20%, average 21-day return
for f in factors:
    r = df.groupby("date")[f].rank(pct=True)
    top = df[r > 0.8].groupby("date")["fwd_ret"].mean()
    bot = df[r <= 0.2].groupby("date")["fwd_ret"].mean()
    print(f"{f}: top20% - bottom20% = {(top - bot).mean():.4f} per month")

con.close()