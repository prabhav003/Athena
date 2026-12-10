"""Streamlit interface for the Nifty 50 quantitative research dashboard."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config.universe import BENCHMARK_TICKER, NIFTY_50_TICKERS, STORE_DIR
from src.factors.denoising import available_filters, denoise_kalman, denoise_wavelet
from src.factors.engineering import engineer_alpha_factors
from src.factors.evaluation import evaluate_factor_signal
from src.ingestion.alt_data import fetch_free_news_sentiment
from src.ingestion.fundamentals import fetch_point_in_time_fundamentals
from src.ingestion.market_data import build_regular_bars, fetch_ohlcv
from src.portfolio.backtest import run_walk_forward_backtest
from src.portfolio.blotter import build_order_blotter
from src.portfolio.optimizers import optimize_weights
from src.utils.metrics import compute_portfolio_metrics, fundamental_law_ir

st.set_page_config(page_title="Nifty 50 Alpha & Portfolio Lab", layout="wide")
st.title("Nifty 50 Quantitative Alpha & Portfolio Dashboard")
st.caption("Free data and research pipeline for Indian equities")

with st.sidebar:
    st.header("Global Controls")
    selected_tickers = st.multiselect("Universe (Nifty 50)", options=NIFTY_50_TICKERS,
                                      default=NIFTY_50_TICKERS[:20])
    period = st.selectbox("History Window", ["1y", "2y", "3y", "5y"], index=2)
    rebalance_days = st.selectbox("Rebalance Frequency (Days)", [5, 10, 21], index=2)
    cost_bps = st.slider("Transaction Cost (bps)", 0.0, 50.0, 10.0, 2.5)
    capital_inr = st.number_input("Portfolio Capital (₹)", 50_000, 100_000_000, 500_000, 50_000)
    refresh_data = st.button("Refresh Market Data", type="primary", use_container_width=True,
                             help="Download the selected history again and update cached Parquet files.")

if refresh_data:
    st.cache_data.clear()
    st.sidebar.success("Market data refresh requested. Cached files will be updated from the data provider.")
if len(selected_tickers) < 5:
    st.warning("Select at least 5 Nifty 50 stocks to run factor and portfolio diagnostics.")
    st.stop()

prices_path = f"{STORE_DIR}/nifty50_ohlcv.parquet"
benchmark_path = f"{STORE_DIR}/nifty50_bench.parquet"
fundamentals_path = f"{STORE_DIR}/nifty50_fund.parquet"
with st.spinner("Loading market and benchmark data..."):
    prices_df = fetch_ohlcv(selected_tickers, period=period, cache_path=prices_path, refresh=refresh_data)
    bench_df = fetch_ohlcv([BENCHMARK_TICKER], period=period, cache_path=benchmark_path, refresh=refresh_data)

if prices_df.empty:
    st.error("No market data returned. Check the network connection or ticker list.")
    st.stop()
prices_df = prices_df.loc[prices_df.index.get_level_values("ticker").isin(selected_tickers)].sort_index()
trading_dates = prices_df.index.get_level_values("date").unique().sort_values()
fund_df = fetch_point_in_time_fundamentals(selected_tickers, trading_dates, reporting_lag_days=45,
                                            cache_path=fundamentals_path, refresh=refresh_data)
factors_df = engineer_alpha_factors(prices_df, fund_df)

tab1, tab2, tab3, tab4 = st.tabs(["1. Data & Bars", "2. Factors & Validation", "3. Portfolio Optimizer", "4. Backtest & Blotter"])

with tab1:
    c1, c2, c3 = st.columns(3)
    ticker_view = c1.selectbox("Inspect Stock", selected_tickers)
    bar_mode = c2.selectbox("Bar Type", ["time", "volume", "dollar"])
    installed_filters = available_filters()
    filter_options = ["none"] + [name for name in ["kalman", "wavelet"] if name in installed_filters]
    filter_mode = c3.selectbox("Denoising Filter", filter_options)
    if len(filter_options) < 3:
        missing = [name for name in ["pykalman", "PyWavelets"]
                   if (name == "pykalman" and "kalman" not in installed_filters)
                   or (name == "PyWavelets" and "wavelet" not in installed_filters)]
        st.caption(f"Optional filters unavailable. Install with: `pip install {' '.join(missing)}`")
    if ticker_view in prices_df.index.get_level_values("ticker"):
        sub = prices_df.xs(ticker_view, level="ticker")
        bars = build_regular_bars(sub, bar_type=bar_mode, n_bars=60)
        if not bars.empty:
            filtered = bars["close"]
            if filter_mode == "kalman":
                filtered = denoise_kalman(filtered)
            elif filter_mode == "wavelet":
                filtered = denoise_wavelet(filtered)
            chart = go.Figure()
            chart.add_trace(go.Candlestick(x=bars.index, open=bars.open, high=bars.high, low=bars.low,
                                           close=bars.close, name="OHLC"))
            chart.add_trace(go.Scatter(x=filtered.index, y=filtered.values, mode="lines", name=f"Close ({filter_mode})"))
            chart.update_layout(height=420, xaxis_rangeslider_visible=False, title=f"{ticker_view} — {bar_mode.title()} Bars")
            st.plotly_chart(chart, use_container_width=True)
    st.subheader("Public News Headlines and Keyword Sentiment")
    st.dataframe(fetch_free_news_sentiment(query=f"{ticker_view.removesuffix('.NS')} stock NSE"), use_container_width=True)

with tab2:
    factor_cols = [c for c in factors_df.columns if c.endswith("_z") or c == "composite_alpha"]
    if not factor_cols:
        st.info("Not enough history to calculate the selected factors yet.")
    else:
        default_factor = factor_cols.index("composite_alpha") if "composite_alpha" in factor_cols else 0
        chosen_factor = st.selectbox("Select Alpha Signal", factor_cols, index=default_factor)
        eval_res = evaluate_factor_signal(prices_df, factors_df[chosen_factor], horizons=(5, 10, 21, 42), n_quantiles=5)
        st.subheader("Information Coefficient and Quintile Summary")
        st.dataframe(eval_res["summary"], use_container_width=True)
        valid_ic = eval_res["ic_series"].dropna(how="all")
        if not valid_ic.empty:
            horizon = "21D" if "21D" in valid_ic.columns else valid_ic.columns[0]
            ic_values = valid_ic[horizon].dropna()
            if not ic_values.empty:
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=ic_values.index, y=ic_values.values, mode="lines", name=f"{horizon} IC"))
                fig.add_trace(go.Scatter(x=ic_values.index, y=ic_values.rolling(21, min_periods=1).mean(),
                                         mode="lines", name="21-session mean"))
                fig.update_layout(height=340, title="Rolling Spearman Information Coefficient")
                st.plotly_chart(fig, use_container_width=True)
            breadth = st.number_input("Estimated Independent Breadth", min_value=0.0, value=10.0, step=1.0)
            st.metric("Fundamental Law IR estimate", f"{fundamental_law_ir(float(ic_values.mean()), breadth):.3f}")
        if not eval_res["detail"].empty:
            chosen_horizon = "21D" if "21D" in eval_res["detail"]["horizon"].unique() else eval_res["detail"]["horizon"].iloc[0]
            qbar = eval_res["detail"].loc[eval_res["detail"].horizon == chosen_horizon].groupby("quantile").fwd_return.mean() * 100
            st.bar_chart(qbar)

with tab3:
    method = st.selectbox("Optimizer", ["risk_parity", "hrp", "equal_weight", "min_vol", "max_sharpe", "kelly_half"])
    allow_short = st.checkbox("Allow Short Weights (Long-Short)", value=False)
    close_wide = prices_df["close"].unstack("ticker").sort_index()
    returns = close_wide.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).tail(126)
    signal = factors_df["composite_alpha"].unstack("ticker").reindex_like(close_wide)
    latest_signal = signal.iloc[-1].dropna() if not signal.empty else pd.Series(dtype=float)
    chosen = [t for t in latest_signal.nlargest(min(15, len(latest_signal))).index if t in returns.columns]
    if chosen:
        weights = optimize_weights(returns[chosen], method=method, allow_short=allow_short)
        st.subheader(f"Target Weights ({method})")
        st.dataframe(weights.rename("weight").to_frame(), use_container_width=True)
        st.subheader("Target vs. Current Orders (₹)")
        st.caption("Enter current share counts to calculate the live trade delta; blank values are treated as zero.")
        current_shares = {}
        for ticker in weights.index:
            current_shares[ticker] = st.number_input(f"Current shares — {ticker}", min_value=-1_000_000,
                                                     max_value=1_000_000, value=0, step=1, key=f"shares_{ticker}")
        blotter = build_order_blotter(weights, close_wide.iloc[-1], float(capital_inr), pd.Series(current_shares))
        st.dataframe(blotter, use_container_width=True)
    else:
        st.info("No current factor scores are available for optimization.")

with tab4:
    backtest_method = st.selectbox("Walk-Forward Allocator", ["risk_parity", "hrp", "equal_weight", "min_vol", "max_sharpe"], key="bt_method")
    strategy = run_walk_forward_backtest(prices_df, factors_df["composite_alpha"], method=backtest_method,
                                         lookback_days=126, rebalance_days=int(rebalance_days),
                                         top_k=min(15, len(selected_tickers)), cost_bps=float(cost_bps))
    benchmark_returns = pd.Series(dtype=float)
    if not bench_df.empty and "ticker" in bench_df.index.names and BENCHMARK_TICKER in bench_df.index.get_level_values("ticker"):
        benchmark_close = bench_df.xs(BENCHMARK_TICKER, level="ticker").close.sort_index()
        benchmark_returns = benchmark_close.pct_change(fill_method=None).reindex(strategy.index).fillna(0.0)
    metrics = compute_portfolio_metrics(strategy, benchmark_returns if not benchmark_returns.empty else None)
    cards = st.columns(5)
    labels = ["Annual Return", "Annual Volatility", "Sharpe", "Information Ratio", "Max Drawdown"]
    keys = ["ann_return", "ann_vol", "sharpe", "info_ratio", "max_drawdown"]
    formats = [".2%", ".2%", ".2f", ".2f", ".2%"]
    for card, label, key, fmt in zip(cards, labels, keys, formats):
        value = metrics[key]
        card.metric(label, format(value, fmt) if np.isfinite(value) else "N/A")
    if not strategy.empty:
        equity = pd.DataFrame({"Strategy": (1.0 + strategy).cumprod()})
        if not benchmark_returns.empty:
            equity["Nifty 50 Benchmark"] = (1.0 + benchmark_returns).cumprod()
        st.line_chart(equity)
    else:
        st.info("The selected history is shorter than the backtest lookback; choose a longer history window.")

