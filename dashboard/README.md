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

Use **Refresh Market Data** in the sidebar to download the selected history again and update cached price and benchmark Parquet files. Current Yahoo fundamental snapshots are not part of the dashboard's portfolio or historical backtest pipeline. The first run needs network access; public data sources can rate-limit requests.

Yahoo Finance's `info` endpoint is a current snapshot, not a historical filing database. The dashboard displays a warning and excludes Yahoo fundamental snapshots from factor evaluation, portfolio selection, and historical backtests. Do not turn the current ratios into historical data by applying an assumed lag; valid historical fundamental tests require archived filings with their original publication dates.

The portfolio workflow is long-only. Each optimizer returns non-negative weights that sum to one; if there are no usable return columns, it returns an empty result. The order blotter assumes zero starting holdings, calculates target value as weight multiplied by capital, rounds share counts down to whole shares, and requires a valid closing price. It rejects negative target weights.
