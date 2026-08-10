import os
import json
import time
import hashlib
import requests

from bs4 import BeautifulSoup
from urllib.parse import urljoin


# ============================================================
# CONFIG
# ============================================================

OUTPUT_FILE = "data/government/policies.jsonl"

BASE_URL = "https://www.pib.gov.in/"

ARCHIVE_URL = (
    "https://archive.pib.gov.in/"
)

START_YEAR = 2011
END_YEAR = 2026


# ============================================================
# IMPORTANT GOVERNMENT MINISTRIES
# ============================================================

MINISTRIES = [

    "Ministry of Finance",

    "Ministry of Commerce and Industry",

    "Ministry of Corporate Affairs",

    "Ministry of Petroleum and Natural Gas",

    "Ministry of Power",

    "Ministry of Heavy Industries",

    "Ministry of Communications",

    "Ministry of Electronics and Information Technology",

    "Ministry of Steel",

    "Ministry of Chemicals and Fertilizers",

    "Ministry of Road Transport and Highways",

    "Ministry of Railways",

    "Ministry of Coal",

    "Ministry of New and Renewable Energy",

    "Ministry of Consumer Affairs",

    "Ministry of Textiles",

    "Department for Promotion of Industry and Internal Trade",

    "Cabinet Secretariat"
]


# ============================================================
# POLICY KEYWORDS
# ============================================================

KEYWORDS = [

    "policy",

    "scheme",

    "reform",

    "investment",

    "FDI",

    "GST",

    "tax",

    "taxation",

    "PLI",

    "production linked incentive",

    "import",

    "export",

    "tariff",

    "subsidy",

    "disinvestment",

    "privatisation",

    "privatization",

    "infrastructure",

    "manufacturing",

    "telecom",

    "spectrum",

    "energy",

    "oil",

    "gas",

    "power",

    "steel",

    "cement",

    "automobile",

    "electric vehicle",

    "pharma",

    "healthcare",

    "banking",

    "finance",

    "capital market",

    "securities",

    "corporate",

    "merger",

    "acquisition",

    "investment",

    "industrial",

    "economic",

    "budget",

    "fiscal",

    "monetary",

    "foreign trade",

    "government approves",

    "cabinet approves",

    "cabinet decision"
]


# ============================================================
# HTTP SESSION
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
        "text/html,application/xhtml+xml"
})


# ============================================================
# CREATE DIRECTORY
# ============================================================

os.makedirs(
    "data/government",
    exist_ok=True
)


# ============================================================
# ARTICLE ID
# ============================================================

def make_id(
    title,
    url
):

    value = (
        str(title)
        + "|"
        + str(url)
    )

    return hashlib.sha256(
        value.encode(
            "utf-8"
        )
    ).hexdigest()


# ============================================================
# LOAD EXISTING IDS
# ============================================================

def load_existing():

    ids = set()

    if not os.path.exists(
        OUTPUT_FILE
    ):

        return ids

    try:

        with open(
            OUTPUT_FILE,
            "r",
            encoding="utf-8"
        ) as f:

            for line in f:

                try:

                    record = json.loads(
                        line
                    )

                    if record.get(
                        "article_id"
                    ):

                        ids.add(
                            record[
                                "article_id"
                            ]
                        )

                except:

                    pass

    except Exception as e:

        print(
            "Could not load existing:",
            e
        )

    return ids


# ============================================================
# CLASSIFY POLICY
# ============================================================

def classify_policy(
    title
):

    title_lower = (
        title.lower()
    )

    matches = []

    for keyword in KEYWORDS:

        if keyword.lower() in title_lower:

            matches.append(
                keyword
            )

    return matches


# ============================================================
# FIND PIB ARCHIVE LINKS
# ============================================================

def get_archive_page():

    try:

        response = session.get(
            ARCHIVE_URL,
            timeout=30
        )

        print(
            "PIB archive status:",
            response.status_code
        )

        if response.status_code != 200:

            return None

        return response.text

    except Exception as e:

        print(
            "Archive error:",
            e
        )

        return None


# ============================================================
# PARSE LINKS
# ============================================================

def parse_links(
    html
):

    soup = BeautifulSoup(
        html,
        "html.parser"
    )

    links = []

    for a in soup.find_all(
        "a",
        href=True
    ):

        title = a.get_text(
            " ",
            strip=True
        )

        href = a.get(
            "href"
        )

        if not title:

            continue

        if not href:

            continue

        full_url = urljoin(
            ARCHIVE_URL,
            href
        )

        links.append({

            "title":
                title,

            "url":
                full_url
        })

    return links


# ============================================================
# SAVE RECORD
# ============================================================

def save_record(
    record,
    output_handle
):

    output_handle.write(
        json.dumps(
            record,
            ensure_ascii=False
        )
        + "\n"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "=" * 70
    )

    print(
        "INDIA GOVERNMENT POLICY DATA"
    )

    print(
        "=" * 70
    )

    print(
        f"Period: {START_YEAR} → {END_YEAR}"
    )

    print(
        "Source: PIB Archives"
    )

    print(
        f"Output: {OUTPUT_FILE}"
    )


    existing_ids = load_existing()

    print(
        f"\nExisting records: "
        f"{len(existing_ids):,}"
    )


    # --------------------------------------------------------
    # Get archive
    # --------------------------------------------------------

    html = get_archive_page()

    if html is None:

        print(
            "\nCould not access PIB archive."
        )

        return


    links = parse_links(
        html
    )


    print(
        f"Links found: "
        f"{len(links):,}"
    )


    new_count = 0


    # --------------------------------------------------------
    # Process links
    # --------------------------------------------------------

    with open(
        OUTPUT_FILE,
        "a",
        encoding="utf-8"
    ) as output_handle:

        for i, item in enumerate(
            links,
            start=1
        ):

            title = item[
                "title"
            ]

            url = item[
                "url"
            ]


            matched_keywords = (
                classify_policy(
                    title
                )
            )


            if not matched_keywords:

                continue


            article_id = make_id(
                title,
                url
            )


            if article_id in existing_ids:

                continue


            record = {

                "article_id":
                    article_id,

                "date":
                    None,

                "title":
                    title,

                "ministry":
                    None,

                "category":
                    "government_policy",

                "keywords":
                    matched_keywords,

                "url":
                    url,

                "source":
                    "PIB",

                "country":
                    "India"
            }


            save_record(
                record,
                output_handle
            )


            existing_ids.add(
                article_id
            )

            new_count += 1


            if new_count % 100 == 0:

                print(
                    f"Saved: "
                    f"{new_count:,}"
                )


    print(
        "\n"
        + "=" * 70
    )

    print(
        "DOWNLOAD COMPLETE"
    )

    print(
        f"New records: "
        f"{new_count:,}"
    )

    print(
        f"Total records: "
        f"{len(existing_ids):,}"
    )

    print(
        f"Saved: "
        f"{OUTPUT_FILE}"
    )

    print(
        "=" * 70
    )


if __name__ == "__main__":

    main()