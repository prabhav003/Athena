# Nifty 50 Quantitative Alpha & Portfolio Dashboard

A Streamlit research dashboard for free Yahoo Finance market data, factor analysis, portfolio construction, walk-forward backtesting, and INR order sizing. Market and fundamental snapshots are cached as Parquet files under `data/store/`.

## Setup and run

```bash
cd /Users/prabhavsinghal/Desktop/Athena/dashboard
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pytest
streamlit run app.py
```

Use **Refresh Market Data** in the sidebar to download the selected history again and update cached price and benchmark Parquet files. The refresh action also refreshes the fundamental snapshot. The first run needs network access; public data sources can rate-limit requests.

Yahoo Finance's `info` endpoint is a current snapshot, not a historical filing database. The fundamental module applies a conservative availability lag and aligns values forward, but valid historical point-in-time fundamental backtests require archived filings.
