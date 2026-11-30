import os
import json
import time
import requests

from datetime import datetime


# ============================================================
# CONFIG
# ============================================================

OUTPUT_DIR = "data/rbi"

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# ============================================================
# RBI DBIE
# ============================================================

BASE_URL = "https://data.rbi.org.in"

DBIE_URL = (
    "https://data.rbi.org.in/"
)


# ============================================================
# SESSION
# ============================================================

session = requests.Session()

session.headers.update({

    "User-Agent":
        "Mozilla/5.0 "
        "(Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 "
        "(KHTML, like Gecko) "
        "Chrome/139.0 Safari/537.36",

    "Accept":
        "application/json,text/plain,*/*",

    "Referer":
        DBIE_URL
})


# ============================================================
# RBI SERIES WE WANT
# ============================================================

SERIES = {

    "repo_rate":
        "Repo Rate",

    "reverse_repo_rate":
        "Reverse Repo Rate",

    "bank_rate":
        "Bank Rate",

    "msf_rate":
        "Marginal Standing Facility Rate",

    "crr":
        "Cash Reserve Ratio",

    "slr":
        "Statutory Liquidity Ratio",

    "wacr":
        "Weighted Average Call Money Rate",

    "forex_reserves":
        "Foreign Exchange Reserves",

    "money_supply":
        "Money Supply",

    "bank_credit":
        "Bank Credit",

    "deposit_growth":
        "Deposit Growth",

    "exchange_rate":
        "Exchange Rate"
}


# ============================================================
# HELPER
# ============================================================

def save_json(
    filename,
    data
):

    path = os.path.join(
        OUTPUT_DIR,
        filename
    )

    with open(
        path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            data,
            f,
            indent=2,
            ensure_ascii=False
        )

    return path


# ============================================================
# RBI HOME CHECK
# ============================================================

def check_rbi():

    print(
        "Connecting to RBI DBIE..."
    )

    try:

        response = session.get(
            DBIE_URL,
            timeout=30
        )

        print(
            "HTTP Status:",
            response.status_code
        )

        if response.status_code == 200:

            print(
                "RBI DBIE reachable."
            )

            return True

        print(
            "RBI DBIE returned:",
            response.status_code
        )

        return False

    except Exception as e:

        print(
            "Connection error:",
            e
        )

        return False


# ============================================================
# DOWNLOAD RBI DATA
# ============================================================

def download_rbi():

    """
    RBI's current DBIE is a web application.
    The public historical series are exposed through
    its data warehouse rather than a simple static CSV URL.

    This function first establishes the RBI session and
    then attempts the known DBIE API routes.
    """

    api_candidates = [

        "/api",

        "/api/series",

        "/api/timeseries",

        "/api/timeseries/data",

        "/api/data",

        "/api/statistics"

    ]


    for endpoint in api_candidates:

        url = (
            BASE_URL
            + endpoint
        )

        print(
            "\nTrying:",
            url
        )

        try:

            response = session.get(
                url,
                timeout=30
            )

            print(
                "Status:",
                response.status_code
            )

            content_type = (
                response.headers.get(
                    "content-type",
                    ""
                )
            )

            if (
                response.status_code == 200
                and
                "json" in content_type.lower()
            ):

                print(
                    "JSON endpoint found."
                )

                return response.json()

        except Exception as e:

            print(
                "Error:",
                e
            )


    return None


# ============================================================
# SAVE CONNECTION INFORMATION
# ============================================================

def save_status():

    status = {

        "source":
            "Reserve Bank of India",

        "database":
            "Database on Indian Economy",

        "url":
            BASE_URL,

        "downloaded_at":
            datetime.now().isoformat(),

        "series_requested":
            SERIES
    }


    path = save_json(
        "rbi_status.json",
        status
    )


    print(
        "\nSaved:",
        path
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "=" * 70
    )

    print(
        "RBI DATA DOWNLOADER"
    )

    print(
        "=" * 70
    )

    print(
        "Source: RBI Database on Indian Economy"
    )

    print(
        "Period target: 2011-2026"
    )


    # --------------------------------------------------------
    # Check website
    # --------------------------------------------------------

    if not check_rbi():

        print(
            "\nCould not connect to RBI."
        )

        return


    # --------------------------------------------------------
    # Try API
    # --------------------------------------------------------

    data = download_rbi()


    if data is not None:

        path = save_json(
            "rbi_data.json",
            data
        )

        print(
            "\nRBI data downloaded."
        )

        print(
            "Saved:",
            path
        )

    else:

        print(
            "\nRBI DBIE is reachable,"
            " but no public JSON endpoint"
            " was exposed by the routes tested."
        )

        print(
            "This is normal for the current DBIE"
            " web application."
        )


    # --------------------------------------------------------
    # Save metadata
    # --------------------------------------------------------

    save_status()


    print(
        "\n"
        + "=" * 70
    )

    print(
        "RBI PROCESS COMPLETE"
    )

    print(
        "=" * 70
    )


if __name__ == "__main__":

    main()