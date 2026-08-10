import os
import json
import hashlib
from datetime import datetime, timezone
from urllib.parse import quote_plus

import feedparser


# ============================================================
# CONFIG
# ============================================================

OUTPUT_FILE = "data/news/google_india_finance.jsonl"

os.makedirs(
    os.path.dirname(OUTPUT_FILE),
    exist_ok=True
)


# ============================================================
# GOOGLE NEWS INDIA SETTINGS
# ============================================================

LANGUAGE = "en-IN"
COUNTRY = "IN"
CEID = "IN:en"


# ============================================================
# SEARCH QUERIES
# ============================================================

QUERIES = [

    # --------------------------------------------------------
    # GENERAL MARKET
    # --------------------------------------------------------

    "Indian stock market",

    "India financial market",

    "Indian equities",

    "Indian stocks",

    "India business finance",


    # --------------------------------------------------------
    # INDICES
    # --------------------------------------------------------

    "NIFTY 50",

    "NIFTY",

    "Sensex",

    "NSE India",

    "BSE India",


    # --------------------------------------------------------
    # CORPORATE
    # --------------------------------------------------------

    "Indian companies earnings",

    "India quarterly results",

    "Indian corporate earnings",

    "India corporate results",

    "Indian company acquisition",

    "India merger acquisition",

    "Indian company investment",

    "India corporate debt",


    # --------------------------------------------------------
    # BANKING / FINANCE
    # --------------------------------------------------------

    "Indian banking",

    "Indian banks",

    "India financial sector",

    "Indian NBFC",

    "India lending",

    "India credit growth",


    # --------------------------------------------------------
    # RBI
    # --------------------------------------------------------

    "RBI",

    "RBI monetary policy",

    "RBI repo rate",

    "RBI interest rates",

    "RBI liquidity",


    # --------------------------------------------------------
    # MACRO
    # --------------------------------------------------------

    "India economy",

    "India GDP",

    "India inflation",

    "India CPI",

    "India WPI",

    "India IIP",

    "India unemployment",

    "India economic growth",


    # --------------------------------------------------------
    # GOVERNMENT / POLICY
    # --------------------------------------------------------

    "India economic policy",

    "India fiscal policy",

    "India Union Budget",

    "India taxation",

    "India GST",

    "India economic reforms",


    # --------------------------------------------------------
    # FOREIGN INVESTMENT
    # --------------------------------------------------------

    "India FDI",

    "India FII",

    "India foreign investment",

    "India institutional investors",


    # --------------------------------------------------------
    # IPO
    # --------------------------------------------------------

    "India IPO",

    "Indian IPO market",

    "NSE IPO",

    "BSE IPO",


    # --------------------------------------------------------
    # CURRENCY
    # --------------------------------------------------------

    "Indian rupee",

    "USD INR",

    "rupee dollar",


    # --------------------------------------------------------
    # COMMODITIES
    # --------------------------------------------------------

    "India crude oil",

    "India gold market",

    "India commodity market",


    # --------------------------------------------------------
    # SECTORS
    # --------------------------------------------------------

    "India IT sector",

    "India banking sector",

    "India automobile sector",

    "India pharma sector",

    "India energy sector",

    "India telecom sector",

    "India infrastructure sector",

    "India FMCG sector",

    "India metal sector"
]


# ============================================================
# GOOGLE NEWS RSS URL
# ============================================================

def build_url(query):

    encoded_query = quote_plus(
        query
    )

    url = (
        "https://news.google.com/rss/search"
        f"?q={encoded_query}"
        f"&hl={LANGUAGE}"
        f"&gl={COUNTRY}"
        f"&ceid={CEID}"
    )

    return url


# ============================================================
# ARTICLE ID
# ============================================================

def create_article_id(
    title,
    link
):

    value = (
        str(title)
        + "|"
        + str(link)
    )

    return hashlib.sha256(
        value.encode(
            "utf-8"
        )
    ).hexdigest()


# ============================================================
# PARSE DATE
# ============================================================

def parse_date(entry):

    if hasattr(
        entry,
        "published_parsed"
    ):

        try:

            dt = datetime(
                *entry.published_parsed[:6],
                tzinfo=timezone.utc
            )

            return dt

        except Exception:

            pass


    return None


# ============================================================
# EXTRACT SOURCE
# ============================================================

def get_source(entry):

    try:

        source = entry.get(
            "source"
        )

        if source:

            if isinstance(
                source,
                dict
            ):

                return source.get(
                    "title"
                )

            return str(
                source
            )

    except Exception:

        pass


    # --------------------------------------------------------
    # Google titles are often:
    #
    # "Headline - Economic Times"
    # --------------------------------------------------------

    title = entry.get(
        "title",
        ""
    )

    if " - " in title:

        return title.rsplit(
            " - ",
            1
        )[1]


    return None


# ============================================================
# CLEAN TITLE
# ============================================================

def clean_title(
    title,
    source
):

    if not title:

        return ""


    title = title.strip()


    # Remove publisher appended by Google
    if source:

        suffix = (
            " - "
            + source
        )

        if title.endswith(
            suffix
        ):

            title = title[
                :-len(suffix)
            ]


    return title.strip()


# ============================================================
# LOAD EXISTING ARTICLES
# ============================================================

def load_existing():

    existing_ids = set()


    if not os.path.exists(
        OUTPUT_FILE
    ):

        return existing_ids


    print(
        "Existing corpus found."
    )


    with open(
        OUTPUT_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        for line in file:

            line = line.strip()

            if not line:

                continue


            try:

                article = json.loads(
                    line
                )

                article_id = article.get(
                    "article_id"
                )

                if article_id:

                    existing_ids.add(
                        article_id
                    )

            except Exception:

                continue


    print(
        f"Existing articles: "
        f"{len(existing_ids):,}"
    )


    return existing_ids


# ============================================================
# FETCH QUERY
# ============================================================

def fetch_query(
    query
):

    url = build_url(
        query
    )


    feed = feedparser.parse(
        url
    )


    if feed.bozo:

        print(
            f"  RSS warning: "
            f"{feed.bozo_exception}"
        )


    return feed.entries


# ============================================================
# PROCESS ARTICLE
# ============================================================

def process_entry(
    entry,
    query
):

    raw_title = entry.get(
        "title",
        ""
    )


    link = entry.get(
        "link",
        ""
    )


    if not raw_title or not link:

        return None


    source = get_source(
        entry
    )


    title = clean_title(
        raw_title,
        source
    )


    dt = parse_date(
        entry
    )


    if dt:

        datetime_string = (
            dt.strftime(
                "%Y-%m-%d %H:%M:%S"
            )
        )

        date_string = (
            dt.strftime(
                "%Y-%m-%d"
            )
        )

    else:

        datetime_string = None

        date_string = None


    article_id = create_article_id(
        title,
        link
    )


    return {

        "article_id":
            article_id,

        "datetime":
            datetime_string,

        "date":
            date_string,

        "title":
            title,

        "source":
            source,

        "url":
            link,

        "query":
            query,

        "collection_source":
            "google_news",

        "country":
            "IN",

        "language":
            "en"
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "=" * 70
    )

    print(
        "GOOGLE NEWS - INDIA FINANCIAL NEWS"
    )

    print(
        "=" * 70
    )


    print(
        f"\nQueries: "
        f"{len(QUERIES)}"
    )


    print(
        f"Output:"
    )

    print(
        OUTPUT_FILE
    )


    # --------------------------------------------------------
    # Existing corpus
    # --------------------------------------------------------

    existing_ids = (
        load_existing()
    )


    # --------------------------------------------------------
    # Current-run duplicate tracking
    # --------------------------------------------------------

    current_ids = set()


    new_articles = []


    # --------------------------------------------------------
    # Search
    # --------------------------------------------------------

    for number, query in enumerate(
        QUERIES,
        start=1
    ):

        print(
            f"\n"
            f"[{number}/{len(QUERIES)}] "
            f"{query}"
        )


        try:

            entries = fetch_query(
                query
            )


            print(
                f"  Results: "
                f"{len(entries)}"
            )


            added = 0


            for entry in entries:

                article = process_entry(
                    entry,
                    query
                )


                if article is None:

                    continue


                article_id = article[
                    "article_id"
                ]


                # Already saved
                if article_id in existing_ids:

                    continue


                # Duplicate between queries
                if article_id in current_ids:

                    continue


                current_ids.add(
                    article_id
                )


                new_articles.append(
                    article
                )


                added += 1


            print(
                f"  New: {added}"
            )


        except Exception as e:

            print(
                f"  ERROR: {e}"
            )


    # ========================================================
    # SORT
    # ========================================================

    new_articles.sort(
        key=lambda article:
            article.get(
                "datetime"
            ) or ""
    )


    # ========================================================
    # SAVE
    # ========================================================

    if new_articles:

        with open(
            OUTPUT_FILE,
            "a",
            encoding="utf-8"
        ) as file:

            for article in new_articles:

                file.write(
                    json.dumps(
                        article,
                        ensure_ascii=False
                    )
                )

                file.write(
                    "\n"
                )


    # ========================================================
    # SUMMARY
    # ========================================================

    print(
        "\n"
        + "=" * 70
    )

    print(
        "GOOGLE NEWS DOWNLOAD COMPLETE"
    )

    print(
        "=" * 70
    )


    print(
        f"\nNew articles: "
        f"{len(new_articles):,}"
    )


    print(
        f"Existing articles: "
        f"{len(existing_ids):,}"
    )


    print(
        f"Total corpus: "
        f"{len(existing_ids) + len(new_articles):,}"
    )


    print(
        "\nSaved:"
    )

    print(
        os.path.abspath(
            OUTPUT_FILE
        )
    )


if __name__ == "__main__":

    main()