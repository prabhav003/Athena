import os
import time
import pandas as pd
import yfinance as yf


# ============================================================
# CONFIGURATION
# ============================================================

START_DATE = "2011-08-08"
END_DATE = "2026-08-09"

OUTPUT_DIR = "data/market_data"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# NIFTY 50 TICKERS
# ============================================================

NIFTY_50 = [
    'RELIANCE'
]


# ============================================================
# DOWNLOAD FUNCTION
# ============================================================

def download_stock(ticker):

    yahoo_ticker = ticker + ".NS"

    print(f"\nDownloading {ticker}...")

    try:

        data = yf.download(
            yahoo_ticker,
            start=START_DATE,
            end=END_DATE,
            interval="1d",
            auto_adjust=False,
            actions=True,
            progress=False
        )

        if data.empty:
            print(f"NO DATA: {ticker}")
            return

        # ----------------------------------------------------
        # Handle yfinance MultiIndex columns
        # ----------------------------------------------------

        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)

        data = data.reset_index()

        # ----------------------------------------------------
        # Rename columns
        # ----------------------------------------------------

        data = data.rename(
            columns={
                "Date": "date",
                "Open": "open",
                "High": "high",
                "Low": "low",
                "Close": "close",
                "Adj Close": "adj_close",
                "Volume": "volume",
                "Dividends": "dividends",
                "Stock Splits": "stock_splits"
            }
        )

        # ----------------------------------------------------
        # Add ticker
        # ----------------------------------------------------

        data["ticker"] = ticker

        # ----------------------------------------------------
        # Format date
        # ----------------------------------------------------

        data["date"] = pd.to_datetime(data["date"]).dt.date

        # ----------------------------------------------------
        # Reorder columns
        # ----------------------------------------------------

        columns = [
            "date",
            "ticker",
            "open",
            "high",
            "low",
            "close",
            "adj_close",
            "volume",
            "dividends",
            "stock_splits"
        ]

        data = data[columns]

        # ----------------------------------------------------
        # Save
        # ----------------------------------------------------

        filename = f"{OUTPUT_DIR}/{ticker}.csv"

        data.to_csv(
            filename,
            index=False
        )

        print(
            f"Saved {ticker}: "
            f"{len(data)} rows -> {filename}"
        )

    except Exception as e:

        print(
            f"ERROR downloading {ticker}: {e}"
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("NIFTY 50 MARKET DATA DOWNLOAD")
    print("=" * 60)

    print(f"Start: {START_DATE}")
    print(f"End:   {END_DATE}")

    for ticker in NIFTY_50:

        download_stock(ticker)

        # Small delay to reduce request pressure
        time.sleep(1)

    print("\n")
    print("=" * 60)
    print("DOWNLOAD COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()