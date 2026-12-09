"""Lightweight public Google News RSS headline sentiment proxy."""

from urllib.parse import quote
import xml.etree.ElementTree as ET

import pandas as pd
import requests


def fetch_free_news_sentiment(query: str = "Nifty 50 OR Indian stock market", max_items: int = 25) -> pd.DataFrame:
    """Fetch RSS headlines with a basic keyword score; failures return an empty frame."""
    columns = ["published", "title", "source", "link", "sentiment"]
    if max_items <= 0:
        return pd.DataFrame(columns=columns)
    url = f"https://news.google.com/rss/search?q={quote(query)}&hl=en-IN&gl=IN&ceid=IN:en"
    positive = {"surge", "rally", "gain", "high", "bull", "profit", "beat", "strong", "growth", "upgrade"}
    negative = {"fall", "drop", "slump", "loss", "bear", "weak", "miss", "cut", "downgrade", "warn"}
    try:
        response = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0 (compatible; ResearchDashboard/1.0)"})
        response.raise_for_status()
        root = ET.fromstring(response.content)
    except (requests.RequestException, ET.ParseError):
        return pd.DataFrame(columns=columns)
    records = []
    for item in root.findall(".//item")[:max_items]:
        title = (item.findtext("title") or "").strip()
        tokens = set("".join(c.lower() if c.isalnum() else " " for c in title).split())
        source = item.findtext("source") or ""
        records.append({"published": item.findtext("pubDate") or "", "title": title, "source": source,
                        "link": item.findtext("link") or "", "sentiment": len(tokens & positive) - len(tokens & negative)})
    return pd.DataFrame(records, columns=columns)
