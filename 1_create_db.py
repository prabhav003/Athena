
import sqlite3

con = sqlite3.connect("nifty.db")

con.executescript("""
CREATE TABLE IF NOT EXISTS companies (
    symbol   TEXT PRIMARY KEY,
    name     TEXT NOT NULL,
    industry TEXT
);

CREATE TABLE IF NOT EXISTS prices (
    symbol    TEXT NOT NULL,
    date      TEXT NOT NULL,
    open      REAL,
    high      REAL,
    low       REAL,
    close     REAL,
    adj_close REAL,
    volume    INTEGER,
    PRIMARY KEY (symbol, date),
    FOREIGN KEY (symbol) REFERENCES companies(symbol)
);


CREATE TABLE IF NOT EXISTS financials (
    symbol       TEXT NOT NULL,
    period_end   TEXT NOT NULL,
    revenue      REAL,
    net_income   REAL,
    eps          REAL,
    total_debt   REAL,
    equity       REAL,
    PRIMARY KEY (symbol, period_end),
    FOREIGN KEY (symbol) REFERENCES companies(symbol)
);

CREATE TABLE IF NOT EXISTS index_prices (
    date  TEXT PRIMARY KEY,
    close REAL
);
""")

con.close()
print("Database created.")