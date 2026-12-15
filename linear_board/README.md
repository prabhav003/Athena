# Nifty 50 ML Alpha Dashboard

Install dependencies with `pip install -r requirements.txt`, then run `streamlit run app.py`.
The app reads `../nifty50.csv` by default, downloads daily prices from Yahoo Finance, and caches them under `data/`.
Use the sidebar to set dates, liquidity, model, and execution settings; train models from the Models tab.
The dashboard includes walk-forward predictions, event-driven portfolios, benchmarks, cost sensitivity, and deflated Sharpe robustness checks.
Models retrain chronologically and report out-of-sample predictions only.
Run the offline synthetic checks with `pytest test_no_lookahead.py`.
