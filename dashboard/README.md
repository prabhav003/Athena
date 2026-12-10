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

Portfolio Capital represents net equity. Target market value is the signed weight multiplied by capital, so negative weights are short exposures and signed target values sum to net capital when weights sum to one. Short-enabled optimizers cap gross exposure at 1.5 times net capital. The order blotter assumes zero starting holdings, reports negative target shares as **OPEN SHORT**, and requires a valid closing price to calculate whole shares.
