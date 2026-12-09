# 5_index.py
import sqlite3
import yfinance as yf

con = sqlite3.connect("nifty.db")

data = yf.Ticker("^NSEI").history(start="2015-01-01").reset_index()
rows = [(d.strftime("%Y-%m-%d"), c) for d, c in zip(data["Date"], data["Close"])]

con.executemany("INSERT OR REPLACE INTO index_prices VALUES (?, ?)", rows)
con.commit()
con.close()
print(len(rows), "index rows saved")