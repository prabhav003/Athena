
import sqlite3
import pandas as pd
import yfinance as yf

con = sqlite3.connect("nifty.db")

# --- 1. Save companies ---
df = pd.read_csv("nifty50.csv")
rows = list(zip(df["Symbol"], df["Company Name"], df["Industry"]))
con.executemany("INSERT OR REPLACE INTO companies VALUES (?, ?, ?)", rows)
con.commit()

# --- 2. Download prices for each company ---
failed = []

for symbol in df["Symbol"]:
    data = yf.Ticker(symbol + ".NS").history(start="2015-01-01", auto_adjust=False)

    if data.empty:
        failed.append(symbol)
        continue

    data = data.reset_index()
    data["symbol"] = symbol
    data["date"] = data["Date"].dt.strftime("%Y-%m-%d")
    data = data.rename(columns={"Open": "open", "High": "high", "Low": "low",
                                "Close": "close", "Adj Close": "adj_close",
                                "Volume": "volume"})
    data = data[["symbol", "date", "open", "high", "low", "close", "adj_close", "volume"]]

    con.executemany("INSERT OR REPLACE INTO prices VALUES (?,?,?,?,?,?,?,?)",
                    data.values.tolist())
    con.commit()
    print(f"{symbol}: {len(data)} rows")

con.close()
print("Failed:", failed)