# 4_financials.py
import sqlite3
import pandas as pd
import yfinance as yf

con = sqlite3.connect("nifty.db")
symbols = [r[0] for r in con.execute("SELECT symbol FROM companies")]

def val(df, name, col):
    """Safely read one number from a yfinance table."""
    if name in df.index and col in df.columns and pd.notna(df.at[name, col]):
        return float(df.at[name, col])
    return None

for sym in symbols:
    t = yf.Ticker(sym + ".NS")
    inc, bs = t.financials, t.balance_sheet      # yearly statements
    if inc.empty:
        print(sym, "- no financials")
        continue

    rows = []
    for col in inc.columns:
        rows.append((
            sym, col.strftime("%Y-%m-%d"),
            val(inc, "Total Revenue", col),
            val(inc, "Net Income", col),
            val(inc, "Basic EPS", col),
            val(bs, "Total Debt", col),
            val(bs, "Stockholders Equity", col),
        ))
    con.executemany("INSERT OR REPLACE INTO financials VALUES (?,?,?,?,?,?,?)", rows)
    con.commit()
    print(sym, len(rows), "years")

con.close()