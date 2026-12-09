
import sqlite3
import pandas as pd

con = sqlite3.connect("nifty.db")

# Check: how many rows per company?
print(pd.read_sql("""
    SELECT symbol, COUNT(*) AS days, MIN(date) AS first, MAX(date) AS last
    FROM prices GROUP BY symbol
""", con))

# Load one stock
rel = pd.read_sql("SELECT * FROM prices WHERE symbol = 'RELIANCE' ORDER BY date",
                  con, parse_dates=["date"])
print(rel.tail())

# Daily returns, from adjusted close
rel["return"] = rel["adj_close"].pct_change()
print(rel[["date", "adj_close", "return"]].tail())

# All stocks side by side: one column per company
all_prices = pd.read_sql("SELECT symbol, date, adj_close FROM prices", con,
                         parse_dates=["date"])
wide = all_prices.pivot(index="date", columns="symbol", values="adj_close")
print(wide.tail())

con.close()