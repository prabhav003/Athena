import os
import time
import requests
import pandas as pd

from io import StringIO


# ============================================================
# CONFIG
# ============================================================

BASE_DIR = "data/fundamentals"

os.makedirs(BASE_DIR, exist_ok=True)


# ============================================================
# NIFTY 50
# ============================================================

NIFTY_50 = [
    "ADANIENT",
    "ADANIPORTS",
    "APOLLOHOSP",
    "ASIANPAINT",
    "AXISBANK",
    "BAJAJ-AUTO",
    "BAJFINANCE",
    "BAJAJFINSV",
    "BEL",
    "BHARTIARTL",
    "CIPLA",
    "COALINDIA",
    "DRREDDY",
    "EICHERMOT",
    "ETERNAL",
    "GRASIM",
    "HCLTECH",
    "HDFCBANK",
    "HDFCLIFE",
    "HEROMOTOCO",
    "HINDALCO",
    "HINDUNILVR",
    "ICICIBANK",
    "INDUSINDBK",
    "INFY",
    "ITC",
    "JIOFIN",
    "JSWSTEEL",
    "KOTAKBANK",
    "LT",
    "M&M",
    "MARUTI",
    "MAXHEALTH",
    "NESTLEIND",
    "NTPC",
    "ONGC",
    "POWERGRID",
    "RELIANCE",
    "SBILIFE",
    "SBIN",
    "SHRIRAMFIN",
    "SUNPHARMA",
    "TATACONSUM",
    "TATASTEEL",
    "TCS",
    "TECHM",
    "TITAN",
    "TRENT",
    "ULTRACEMCO",
    "WIPRO"
]


# ============================================================
# SCREENER SYMBOLS
# ============================================================

SCREENER_SYMBOLS = {
    "ADANIENT": "ADANIENT",
    "ADANIPORTS": "ADANIPORTS",
    "APOLLOHOSP": "APOLLOHOSP",
    "ASIANPAINT": "ASIANPAINT",
    "AXISBANK": "AXISBANK",
    "BAJAJ-AUTO": "BAJAJ_AUTO",
    "BAJFINANCE": "BAJFINANCE",
    "BAJAJFINSV": "BAJAJFINSV",
    "BEL": "BEL",
    "BHARTIARTL": "BHARTIARTL",
    "CIPLA": "CIPLA",
    "COALINDIA": "COALINDIA",
    "DRREDDY": "DRREDDY",
    "EICHERMOT": "EICHERMOT",
    "ETERNAL": "ZOMATO",
    "GRASIM": "GRASIM",
    "HCLTECH": "HCLTECH",
    "HDFCBANK": "HDFCBANK",
    "HDFCLIFE": "HDFCLIFE",
    "HEROMOTOCO": "HEROMOTOCO",
    "HINDALCO": "HINDALCO",
    "HINDUNILVR": "HINDUNILVR",
    "ICICIBANK": "ICICIBANK",
    "INDUSINDBK": "INDUSINDBK",
    "INFY": "INFY",
    "ITC": "ITC",
    "JIOFIN": "JIOFIN",
    "JSWSTEEL": "JSWSTEEL",
    "KOTAKBANK": "KOTAKBANK",
    "LT": "LT",
    "M&M": "M_M",
    "MARUTI": "MARUTI",
    "MAXHEALTH": "MAXHEALTH",
    "NESTLEIND": "NESTLEIND",
    "NTPC": "NTPC",
    "ONGC": "ONGC",
    "POWERGRID": "POWERGRID",
    "RELIANCE": "RELIANCE",
    "SBILIFE": "SBILIFE",
    "SBIN": "SBIN",
    "SHRIRAMFIN": "SHRIRAMFIN",
    "SUNPHARMA": "SUNPHARMA",
    "TATACONSUM": "TATACONSUM",
    "TATASTEEL": "TATASTEEL",
    "TCS": "TCS",
    "TECHM": "TECH_M",
    "TITAN": "TITAN",
    "TRENT": "TRENT",
    "ULTRACEMCO": "ULTRACEMCO",
    "WIPRO": "WIPRO"
}


# ============================================================
# HTTP SESSION
# ============================================================

session = requests.Session()

session.headers.update({
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 "
        "(KHTML, like Gecko) "
        "Chrome/139.0.0.0 Safari/537.36"
    ),
    "Accept": (
        "text/html,application/xhtml+xml,"
        "application/xml;q=0.9,*/*;q=0.8"
    ),
    "Accept-Language": "en-US,en;q=0.9"
})


# ============================================================
# PROCESS ONE COMPANY
# ============================================================

def process_company(ticker):

    symbol = SCREENER_SYMBOLS[ticker]

    print("\n" + "=" * 60)
    print(f"PROCESSING {ticker}")
    print("=" * 60)

    company_dir = os.path.join(
        BASE_DIR,
        ticker
    )

    os.makedirs(
        company_dir,
        exist_ok=True
    )

    url = f"https://www.screener.in/company/{symbol}/"

    try:

        # ----------------------------------------------------
        # DOWNLOAD
        # ----------------------------------------------------

        response = session.get(
            url,
            timeout=30
        )

        print(
            f"HTTP Status: {response.status_code}"
        )

        response.raise_for_status()

        html = response.text

        print(
            f"Downloaded: {len(html):,} characters"
        )

        # ----------------------------------------------------
        # SAVE RAW HTML
        # ----------------------------------------------------

        raw_file = os.path.join(
            BASE_DIR,
            f"{ticker}_raw.html"
        )

        with open(
            raw_file,
            "w",
            encoding="utf-8"
        ) as f:

            f.write(html)

        print(
            f"Raw HTML: {raw_file}"
        )

        # ----------------------------------------------------
        # PARSE TABLES
        # ----------------------------------------------------

        tables = pd.read_html(
            StringIO(html)
        )

        print(
            f"Tables found: {len(tables)}"
        )

        # ----------------------------------------------------
        # SAVE TABLES
        # ----------------------------------------------------

        for i, table in enumerate(tables):

            filename = os.path.join(
                company_dir,
                f"table_{i}.csv"
            )

            table.to_csv(
                filename,
                index=False
            )

            print(
                f"  table_{i}.csv "
                f"{table.shape[0]} rows x "
                f"{table.shape[1]} columns"
            )

        return True

    except Exception as e:

        print(
            f"\nFAILED: {ticker}"
        )

        print(
            f"Error type: {type(e).__name__}"
        )

        print(
            f"Error: {e}"
        )

        return False


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n")
    print("#" * 60)
    print("# NIFTY 50 FUNDAMENTALS")
    print("#" * 60)

    successful = []
    failed = []

    for number, ticker in enumerate(
        NIFTY_50,
        start=1
    ):

        print(
            f"\n[{number}/50]"
        )

        if process_company(ticker):

            successful.append(ticker)

        else:

            failed.append(ticker)

        time.sleep(2)


    # ========================================================
    # SUMMARY
    # ========================================================

    print("\n")
    print("#" * 60)
    print("# COMPLETE")
    print("#" * 60)

    print(
        f"Successful: {len(successful)}/50"
    )

    print(
        f"Failed: {len(failed)}/50"
    )

    if failed:

        print("\nFailed companies:")

        for ticker in failed:

            print(
                f"  {ticker}"
            )


    # ========================================================
    # LOG
    # ========================================================

    log = []

    for ticker in successful:

        log.append({
            "ticker": ticker,
            "status": "success"
        })

    for ticker in failed:

        log.append({
            "ticker": ticker,
            "status": "failed"
        })

    pd.DataFrame(log).to_csv(
        os.path.join(
            BASE_DIR,
            "download_log.csv"
        ),
        index=False
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    main()