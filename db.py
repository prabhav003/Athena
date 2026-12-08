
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
""")

con.close()
print("Database created.")