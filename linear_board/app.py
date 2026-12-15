"""Streamlit interface for the Nifty 50 walk-forward alpha dashboard."""
from __future__ import annotations

from datetime import date
from pathlib import Path
import time

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import core


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DEFAULT_CSV = ROOT.parent / "nifty50.csv"
DEFAULT_START = date(2020, 1, 1)

st.set_page_config(page_title="Nifty 50 ML Alpha Dashboard", page_icon="📈", layout="wide")
st.title("Nifty 50 ML Alpha Dashboard")
st.caption("Leakage aware, walk forward forecasts and out of sample strategy analysis")


@st.cache_data(show_spinner=False)
def cached_universe(csv_bytes):
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".csv") as f:
        f.write(csv_bytes); f.flush()
        return core.load_universe(f.name)


@st.cache_data(show_spinner=False)
def cached_panel(raw, industry_items, winsorise=True):
    return core.build_panel(raw, pd.Series(dict(industry_items)), min_obs=504, winsorise=winsorise)


@st.cache_data(show_spinner=False)
def cached_backtest(panel, preds, h, mode, k, min_positions, sign_filter,
                    rebalance_every, execution, commission_bps, slippage_bps,
                    borrow_bps, capital):
    return core.backtest(panel, preds, h, mode, k, min_positions, sign_filter,
                         rebalance_every, execution, commission_bps, slippage_bps,
                         borrow_bps, capital)


@st.cache_data(show_spinner=False)
def cached_benchmarks(panel, preds, rebalance_every, execution, capital, nsei):
    return core.benchmarks(panel, preds, rebalance_every, execution, capital, nsei)


today = date.today()
with st.sidebar:
    st.header("Data")
    uploaded = st.file_uploader("Nifty 50 constituent CSV", type="csv", help="Needs Company Name, Industry, Symbol, Series, and ISIN Code columns.")
    if uploaded is not None:
        csv_bytes = uploaded.getvalue()
        csv_name = uploaded.name
    elif DEFAULT_CSV.exists():
        csv_bytes = DEFAULT_CSV.read_bytes()
        csv_name = DEFAULT_CSV.name
    else:
        csv_bytes = None; csv_name = ""
    start = st.date_input("Start date", value=DEFAULT_START)
    end = st.date_input("End date (exclusive)", value=today)
    top_n = st.slider("Most liquid stocks", 10, 50, 25)
    refresh = st.button("Refresh price data", type="primary", width="stretch")
    st.divider()
    st.header("Training")
    horizon = st.selectbox("Target holding period", core.HORIZONS, index=1, format_func=lambda x: f"{x} trading day" + ("s" if x > 1 else ""))
    window = st.selectbox("Training window", ["expanding", "rolling"])
    rolling_days = st.number_input("Rolling window (days)", 126, 2520, 504, 21, disabled=window != "rolling")
    min_train = st.number_input("Minimum training history", 126, 2520, 504, 21)
    retrain_every = st.number_input("Retrain every (days)", 1, 252, 21, 1)
    winsorise = st.checkbox("Winsorize historical returns", value=True)
    rank_features = st.checkbox("Cross-sectional rank transform", value=False)
    ridge_alpha = st.select_slider("Ridge alpha", options=[1, 10, 100, 1000, 10000], value=1000)
    lasso_alpha = st.select_slider("Lasso alpha", options=[1e-6, 1e-5, 3e-5, 1e-4, 3e-4], value=1e-5, format_func=lambda x: f"{x:g}")
    autotune = st.checkbox("Auto tune Ridge and Lasso", value=False)
    st.divider()
    st.header("Strategy")
    mode = st.selectbox("Portfolio", ["Long-only", "Long-short"])
    max_k = min(15, top_n) if mode == "Long-only" else max(1, top_n // 2)
    k = st.select_slider("Names per leg", options=list(range(1, max_k + 1)), value=min(5, max_k))
    max_min_positions = min(10, k)
    min_positions = st.slider("Minimum positions per side", 1, max_min_positions, min(3, max_min_positions))
    sign_filter = st.checkbox("Longs need positive signals; shorts need negative signals", value=True)
    rebalance_every = st.selectbox("Rebalance every (trading days)", [1, 5, 10, 21], index=1)
    execution = st.selectbox("Execution", ["Next-day open", "Next-day close", "Same-day close"])
    if execution == "Same-day close":
        st.warning("Same-day close execution can look ahead because signals use that day’s close. Use it for comparison only.")
    commission_bps = st.slider("Commission (bps per side)", 0, 100, 10)
    slippage_bps = st.slider("Slippage (bps per side)", 0, 100, 5)
    borrow_bps = st.slider("Short borrow cost (bps/year)", 0, 1000, 0)
    capital = st.number_input("Starting capital (INR)", 10_000, 100_000_000, 1_000_000, 100_000)
    rf = st.number_input("Risk-free rate (%)", 0.0, 20.0, 0.0, 0.25) / 100

if csv_bytes is None:
    st.error("Upload the Nifty 50 CSV to begin.")
    st.stop()
if start >= end:
    st.error("End date must be after start date.")
    st.stop()

try:
    universe = cached_universe(csv_bytes)
except Exception as exc:
    st.error(f"Could not read {csv_name}: {exc}")
    st.stop()

left, right = st.columns([3, 2])
left.write(f"**{len(universe)} equity constituents** from `{csv_name}` · {universe.industry.nunique()} industries")
right.caption(f"Prices: {start.isoformat()} through {end.isoformat()} · default begins 2020-01-01")

if "raw_prices" not in st.session_state or refresh or st.session_state.get("download_range") != (str(start), str(end)) or st.session_state.get("universe_symbols") != tuple(universe.index):
    progress = st.progress(0, text="Downloading daily OHLCV data…")
    try:
        tickers = list(universe.index) + ["^NSEI"]
        raw_prices, failed = core.download_prices(tickers, start, end, DATA_DIR, refresh=refresh)
        st.session_state.raw_prices = raw_prices
        st.session_state.failed_downloads = failed
        st.session_state.download_range = (str(start), str(end))
        st.session_state.universe_symbols = tuple(universe.index)
    except Exception as exc:
        st.error(f"Price download failed: {exc}")
        st.stop()
    finally:
        progress.empty()
else:
    raw_prices = st.session_state.raw_prices
    failed = st.session_state.get("failed_downloads", [])

equity_raw = {t: raw_prices[t] for t in universe.index if t in raw_prices}
if not equity_raw:
    st.error("No constituent prices are available. Check the date range or network connection, then refresh.")
    st.stop()
try:
    panel, feature_cols, dropped = cached_panel(equity_raw, tuple(universe.industry.items()), winsorise)
except Exception as exc:
    st.error(f"Could not prepare price features: {exc}")
    st.stop()
panel = core.add_liquid(panel, top_n)

if failed:
    st.warning(f"Price downloads failed for {len(failed)} ticker(s): {', '.join(failed[:12])}" + (" …" if len(failed) > 12 else ""))

tabs = st.tabs(["Data", "Features", "Models", "Predictions & IC", "Strategy", "Compare", "Robustness"])

with tabs[0]:
    st.subheader("Universe and price coverage")
    st.warning("Survivorship bias: the supplied CSV is the current Nifty 50 universe applied back through the selected history. Removed constituents are not reconstructed.")
    a, b, c, d = st.columns(4)
    a.metric("Universe", len(universe)); b.metric("Downloaded", len(equity_raw)); c.metric("Usable history", panel.index.get_level_values("ticker").nunique()); d.metric("Dropped (< 504 days)", len(dropped))
    display = universe.copy()
    counts = panel.groupby(level="ticker").size().rename("observations")
    display = display.join(counts).join(pd.Series(dropped, name="drop_reason"))
    st.dataframe(display.reset_index(drop=True), width="stretch", hide_index=True)
    if dropped:
        with st.expander("Dropped tickers and reasons"):
            st.dataframe(pd.Series(dropped, name="reason").rename_axis("ticker").reset_index(), width="stretch", hide_index=True)
    st.caption(f"Local cache: `{DATA_DIR.relative_to(ROOT)}/prices.parquet` and `meta.json`. Cached prices load on startup; use Refresh price data to replace them.")

with tabs[1]:
    st.subheader("Feature inspection")
    ticker = st.selectbox("Ticker", options=sorted(panel.index.get_level_values("ticker").unique()), format_func=lambda t: f"{universe.loc[t, 'company']} ({t})")
    one = panel.xs(ticker, level="ticker").sort_index()
    n1, n2, n3 = st.columns(3)
    n1.metric("Price rows", len(one)); n2.metric("Current liquidity rank", int(one.liq_rank.dropna().iloc[-1]) if one.liq_rank.notna().any() else "—"); n3.metric("Industry", universe.loc[ticker, "industry"])
    st.plotly_chart(px.line(one.reset_index(), x="date", y="adj_close", title="Adjusted close"), width="stretch")
    st.plotly_chart(px.line(one.reset_index(), x="date", y="rsi", title="RSI (Wilder 14)").add_hline(y=30, line_dash="dash").add_hline(y=70, line_dash="dash"), width="stretch")
    corr_features = ["rsi", "bb_high", "bb_low", "atr", "macd"] + [f"return_{h}d" for h in core.RETURN_LAGS]
    st.plotly_chart(px.imshow(one[corr_features].corr(), text_auto=".2f", zmin=-1, zmax=1,
        color_continuous_scale="RdBu_r", title="Non-dummy feature correlation"), width="stretch")
    one["rsi_bucket"] = pd.cut(one["rsi"], [0, 30, 70, 100], labels=["(0, 30]", "(30, 70]", "(70, 100]"], include_lowest=True)
    bucket_returns = one.groupby("rsi_bucket", observed=False)[f"fwd_{horizon}d"].agg(["mean", "median", "count"])
    st.subheader("Forward return by RSI bucket")
    st.dataframe(bucket_returns, width="stretch")
    default_liquidity = [t for t in ["RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS", "ICICIBANK.NS"] if t in panel.index.get_level_values("ticker")]
    liquidity_names = st.multiselect("Liquidity history", sorted(panel.index.get_level_values("ticker").unique()), default=default_liquidity)
    if liquidity_names:
        liquid_view = panel.reset_index()
        liquid_view = liquid_view[liquid_view.ticker.isin(liquidity_names)]
        st.plotly_chart(px.line(liquid_view, x="date", y="tv21", color="ticker", title="21-day traded value by ticker"), width="stretch")
    st.caption("Feature previews use only information available through each date. Rolling features are not backfilled.")
    st.dataframe(one[feature_cols + [f"target_{horizon}d", "tv21", "liq_rank", "liquid"]].tail(30), width="stretch")

settings = {"start": str(start), "top_n": top_n, "h": horizon, "window": window,
            "rolling_days": rolling_days, "min_train_days": min_train,
            "retrain_every": retrain_every, "ridge_alpha": ridge_alpha,
            "lasso_alpha": lasso_alpha, "autotune": autotune,
            "winsorise": winsorise, "rank_features": rank_features}
if "results" not in st.session_state: st.session_state.results = {}
if "trials" not in st.session_state: st.session_state.trials = {}

with tabs[2]:
    st.subheader("Walk-forward model training")
    st.write("A target horizon embargo separates each training window from its prediction block. Scaling is fit on the training rows only.")
    st.caption(f"Eligible feature columns: {len(feature_cols)} · Liquid universe: top {top_n} per date · Target: {horizon} day(s)")
    bcols = st.columns(5)
    train_choices = ["OLS", "LR", "Ridge", "Lasso"]
    clicked = [bcols[i].button(f"Train {name}", width="stretch") for i, name in enumerate(train_choices)]
    clicked.append(bcols[4].button("Train all", type="primary", width="stretch"))
    to_train = train_choices if clicked[-1] else [name for name, click in zip(train_choices, clicked) if click]
    if to_train:
        for name in to_train:
            bar = st.progress(0, text=f"Training {name}…")
            try:
                result = core.walk_forward(panel, feature_cols, name, horizon, window,
                    int(rolling_days), int(min_train), int(retrain_every), ridge_alpha,
                    lasso_alpha, autotune, rank_features=rank_features,
                    winsorise=winsorise,
                    progress_cb=lambda p: bar.progress(min(int(p*100), 100), text=f"Training {name}: {int(p*100)}%"))
                result["settings"] = dict(settings)
                st.session_state.results[name] = result
                strategy_hash = repr((mode, k, min_positions, sign_filter, rebalance_every,
                                      execution, commission_bps, slippage_bps, borrow_bps, capital))
                trial_key = (name, repr(sorted(settings.items())), strategy_hash)
                trial_returns = cached_backtest(panel, result["preds"], horizon, mode, k,
                    min_positions, sign_filter, rebalance_every, execution,
                    commission_bps, slippage_bps, borrow_bps, capital)["returns"]
                daily_excess = trial_returns - rf / 252
                trial_sr = float(daily_excess.mean() / daily_excess.std(ddof=1)) if len(daily_excess) > 1 and daily_excess.std(ddof=1) else 0.0
                st.session_state.trials[trial_key] = {"sharpe": trial_sr, "trained_at": result["trained_at"]}
                st.success(f"{name}: {len(result['preds']):,} out-of-sample predictions from {len(result['retrains']):,} retrains.")
            except Exception as exc:
                st.error(f"{name} could not train: {exc}")
            finally:
                bar.empty()
    results = st.session_state.results
    if results:
        for name, result in results.items():
            if result.get("settings") != settings:
                st.warning("Settings changed since training. Retrain to update displayed results.")
                break
        metric_rows = []
        for name, result in results.items():
            m = core.pred_metrics(result["preds"], result["params"]["h"])
            metric_rows.append({"Model": name, "Mean IC": m.get("mean_ic"), "Median IC": m.get("median_ic"), "IC IR": m.get("ic_ir"), "IC t-stat": m.get("ic_t"), "RMSE": m.get("rmse"), "R²": m.get("r2"), "Direction accuracy": m.get("directional_accuracy"), "Spread (bps)": m.get("spread_bps"), "Predictions": m.get("n")})
        st.dataframe(pd.DataFrame(metric_rows).set_index("Model"), width="stretch")
        model_name = st.selectbox("Inspect trained model", list(results))
        result = results[model_name]
        model_h = result["params"]["h"]
        predictions = result["preds"]
        ic = core.ic_series(predictions).dropna()
        if model_h > 1: ic = ic.iloc[::model_h]
        col1, col2 = st.columns(2)
        col1.plotly_chart(px.histogram(ic, nbins=40, title="Daily cross-sectional information coefficient"), width="stretch")
        col2.plotly_chart(px.line(ic.rename("IC").reset_index(), x="date", y="IC", title="IC through time"), width="stretch")
        qr = core.quantile_returns(panel, predictions, model_h)
        if not qr.empty:
            st.plotly_chart(px.line(qr.mean().rename_axis("Prediction quintile").rename("Forward return").reset_index(), x="Prediction quintile", y="Forward return", title="Mean target return by prediction quintile"), width="stretch")
        st.subheader("Coefficient paths")
        coef = result["coefs"]
        if not coef.empty:
            top_features = coef.iloc[-1].abs().nlargest(15).index
            latest_coef = coef.iloc[-1][top_features].rename_axis("Feature").rename("Coefficient").reset_index()
            st.plotly_chart(px.bar(latest_coef.sort_values("Coefficient"), x="Coefficient", y="Feature", orientation="h", title="Latest fitted coefficients (largest absolute values)"), width="stretch")
            selected_features = st.multiselect("Features to plot", feature_cols, default=list(coef.abs().mean().nlargest(8).index))
            if selected_features:
                plot_coef = coef[selected_features].rename_axis("model_date").reset_index().melt("model_date", var_name="feature", value_name="coefficient")
                st.plotly_chart(px.line(plot_coef, x="model_date", y="coefficient", color="feature"), width="stretch")
            sampled = coef.iloc[::max(int(model_h), 1)]
            coef_stats = pd.DataFrame({"mean": sampled.mean(), "std": sampled.std(ddof=1),
                                       "n": sampled.notna().sum()})
            coef_stats["t_stat"] = coef_stats["mean"] / (coef_stats["std"] / np.sqrt(coef_stats["n"].clip(lower=1)))
            st.caption("Coefficient premium and t-stat use every h-th retrain to reduce overlapping samples.")
            st.dataframe(coef_stats.sort_values("mean", key=lambda x: x.abs(), ascending=False).head(20), width="stretch")
            st.dataframe(result["retrains"].tail(50), width="stretch", hide_index=True)
        st.subheader("OLS diagnostics")
        diag = core.ols_diagnostics(panel, feature_cols, model_h)
        if diag:
            ds = st.columns(6)
            ds[0].metric("R²", f"{diag['r2']:.4f}"); ds[1].metric("F-test p", f"{diag['f_pvalue']:.3g}"); ds[2].metric("Jarque–Bera p", f"{diag['jb_pvalue']:.3g}"); ds[3].metric("Breusch–Pagan p", f"{diag['bp_f_pvalue']:.3g}"); ds[4].metric("Durbin–Watson", f"{diag['durbin_watson']:.3f}"); ds[5].metric("Rows", f"{diag['nobs']:,}")
            with st.expander("Full OLS summary"):
                st.text(diag["summary"])
            residual_col, acf_col = st.columns(2)
            residuals = diag["residuals"].dropna()
            sigma = residuals.std(ddof=1)
            grid = np.linspace(residuals.min(), residuals.max(), 200)
            normal_density = np.exp(-0.5 * ((grid - residuals.mean()) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi)) if sigma > 0 else np.zeros_like(grid)
            residual_fig = go.Figure([go.Histogram(x=residuals, histnorm="probability density", nbinsx=50, name="Residuals"),
                                      go.Scatter(x=grid, y=normal_density, name="Normal reference")])
            residual_fig.update_layout(title="In-sample residuals vs normal reference")
            residual_col.plotly_chart(residual_fig, width="stretch")
            acf_col.plotly_chart(px.bar(diag["acf"].rename_axis("Lag").rename("Autocorrelation").reset_index(), x="Lag", y="Autocorrelation", title="Residual autocorrelation"), width="stretch")
            with st.expander("Ljung–Box autocorrelation tests"):
                st.dataframe(diag["ljung_box"], width="stretch")
        with st.expander("Fama–MacBeth cross-sectional regression"):
            if st.button("Run Fama–MacBeth", key="run_fmb"):
                st.session_state.fmb_result = core.fama_macbeth(panel, model_h)
            if "fmb_result" in st.session_state:
                st.dataframe(st.session_state.fmb_result, width="stretch")
    else:
        st.info("Train a model to view out-of-sample metrics and charts.")

with tabs[3]:
    st.subheader("Out-of-sample predictions and IC")
    if not st.session_state.results:
        st.info("Train at least one model first.")
    else:
        chosen = st.selectbox("Model", list(st.session_state.results), key="monitor_model")
        result = st.session_state.results[chosen]
        preds = result["preds"]
        monitor = core.oos_monitor(preds, result["params"]["h"])
        st.plotly_chart(px.line(monitor.reset_index(), x="date", y="ic", title="Daily out-of-sample IC"), width="stretch")
        c1, c2 = st.columns(2)
        c1.plotly_chart(px.line(monitor.reset_index(), x="date", y="rmse", title="Daily prediction RMSE"), width="stretch")
        c2.plotly_chart(px.line(monitor.reset_index(), x="date", y="spread_bps", title="Positive vs negative signal spread (bps)"), width="stretch")
        decay = core.signal_decay(panel, preds)
        st.subheader("Signal decay across forward horizons")
        st.dataframe(decay, width="stretch")
        latest_date = preds.index.get_level_values("date").max()
        latest = preds.xs(latest_date, level="date").sort_values("pred", ascending=False)
        latest = latest.join(universe[["company", "industry"]])
        if latest_date in panel.index.get_level_values("date"):
            latest = latest.join(panel.xs(latest_date, level="date")[["tv21", "rsi"]], how="left")
        st.subheader("Latest prediction cross-section")
        st.caption(f"Prediction date: {pd.Timestamp(latest_date).date()}. Forward returns may be unavailable for the most recent observations.")
        st.dataframe(latest, width="stretch")

with tabs[4]:
    st.subheader("Event-driven strategy backtest")
    if not st.session_state.results:
        st.info("Train at least one model first.")
    else:
        chosen = st.selectbox("Model", list(st.session_state.results), key="strategy_model")
        preds = st.session_state.results[chosen]["preds"]
        bt = cached_backtest(panel, preds, st.session_state.results[chosen]["params"]["h"],
            mode, k, min_positions, sign_filter, rebalance_every, execution,
            commission_bps, slippage_bps, borrow_bps, capital)
        strategy_hash = repr((mode, k, min_positions, sign_filter, rebalance_every,
                              execution, commission_bps, slippage_bps, borrow_bps, capital))
        trial_key = (chosen, repr(sorted(st.session_state.results[chosen].get("settings", {}).items())), strategy_hash)
        excess = bt["returns"] - rf / 252
        trial_sr = float(excess.mean() / excess.std(ddof=1)) if len(excess) > 1 and excess.std(ddof=1) else 0.0
        st.session_state.trials[trial_key] = {"sharpe": trial_sr,
            "trained_at": st.session_state.results[chosen]["trained_at"]}
        nsei = raw_prices.get("^NSEI", pd.DataFrame())
        nsei_col = "Close" if "close" in execution.lower() else "Open"
        nsei_returns = nsei[nsei_col].pct_change().rename("Nifty 50") if not nsei.empty and nsei_col in nsei else None
        benchmark = cached_benchmarks(panel, preds, rebalance_every, execution, capital, nsei_returns)
        traces = [go.Scatter(x=bt["equity"].index, y=bt["equity"], name="Net strategy"),
                  go.Scatter(x=bt["equity_gross"].index, y=bt["equity_gross"], name="Gross strategy"),
                  go.Scatter(x=benchmark["equal_weight_equity"].index, y=benchmark["equal_weight_equity"], name="Equal-weight universe")]
        if nsei_returns is not None:
            traces.append(go.Scatter(x=benchmark["nifty_equity"].index, y=benchmark["nifty_equity"], name="Nifty 50 buy-and-hold"))
        st.plotly_chart(go.Figure(traces).update_layout(title="Daily out-of-sample strategy and benchmarks", yaxis_title="Portfolio value (INR)"), width="stretch")
        stats = core.perf_stats(bt["returns"], rf, benchmark["nifty"] if not benchmark["nifty"].empty else None)
        stat_cols = st.columns(min(len(stats), 6))
        for i, (key, val) in enumerate(stats.items()):
            stat_cols[i % len(stat_cols)].metric(key, f"{val:.3f}" if isinstance(val, (float, np.floating)) and np.isfinite(val) else str(val))
        stats_net = core.perf_stats(bt["returns"], rf)
        stats_gross = core.perf_stats(bt["returns_gross"], rf)
        st.metric("Cost drag (CAGR gross − net)", f"{stats_gross.get('CAGR', np.nan) - stats_net.get('CAGR', np.nan):.2%}")
        if not bt["trades"].empty:
            pcols = st.columns(3)
            pcols[0].metric("Mean trade participation", f"{bt['trades'].participation.mean():.2%}")
            pcols[1].metric("Max trade participation", f"{bt['trades'].participation.max():.2%}")
            pcols[2].metric("Average daily turnover", f"{bt['turnover'].mean():.2%}")
        weights = core.target_weights(preds, k, mode, min_positions, sign_filter, rebalance_every)
        vectorized = core.vectorized_backtest(panel, weights, execution, capital)
        if len(vectorized) and len(bt["equity_gross"]):
            aligned = bt["equity_gross"].to_frame("event").join(vectorized.rename("vectorized"), how="inner")
            difference = (aligned.event - aligned.vectorized).abs().max() if len(aligned) else np.nan
            st.metric("Event vs vectorized gross NAV max difference", f"₹{difference:,.6f}" if np.isfinite(difference) else "—")
        dd = core.drawdown_table(bt["equity"], top=5)
        st.subheader("Largest drawdowns")
        st.dataframe(dd, width="stretch", hide_index=True)
        st.subheader("Portfolio exposures")
        if not bt["exposure"].empty:
            st.plotly_chart(px.area(bt["exposure"].reset_index(), x="date", y=["long_value", "short_value", "cash"], title="Cash and gross exposures"), width="stretch")
            st.dataframe(bt["exposure"].tail(50), width="stretch")
        st.subheader("Trades and participation")
        st.dataframe(bt["trades"].tail(100), width="stretch", hide_index=True)
        st.dataframe(bt["periods"].tail(100), width="stretch", hide_index=True)
        st.caption("Orders execute at the selected open or close. Costs include commission, slippage, and daily short borrow. Missing prices carry existing positions at the last valid mark.")

with tabs[5]:
    st.subheader("Compare trained models")
    if not st.session_state.results:
        st.info("Train models to compare their out-of-sample predictions.")
    else:
        choices = st.multiselect("Models", list(st.session_state.results), default=list(st.session_state.results))
        rows = []
        equity_traces = []
        for name in choices:
            r = st.session_state.results[name]
            m = core.pred_metrics(r["preds"], r["params"]["h"])
            strategy = cached_backtest(panel, r["preds"], r["params"]["h"], mode, k,
                min_positions, sign_filter, rebalance_every, execution,
                commission_bps, slippage_bps, borrow_bps, capital)
            strategy_stats = core.perf_stats(strategy["returns"], rf)
            rows.append({"Model": name, **{k: v for k, v in m.items() if k != "ic_series"},
                         "Net CAGR": strategy_stats.get("CAGR"), "Net Sharpe": strategy_stats.get("Sharpe")})
            equity_traces.append(go.Scatter(x=strategy["equity"].index, y=strategy["equity"], name=name))
        if rows:
            st.dataframe(pd.DataFrame(rows).set_index("Model"), width="stretch")
            series = []
            for name in choices:
                s = core.ic_series(st.session_state.results[name]["preds"]).rename(name)
                series.append(s)
            st.plotly_chart(px.line(pd.concat(series, axis=1).reset_index(), x="date", y=choices, title="Out-of-sample IC comparison"), width="stretch")
            st.plotly_chart(go.Figure(equity_traces).update_layout(title="Net strategy equity by trained model", yaxis_title="Portfolio value (INR)"), width="stretch")
            st.caption("All charts and comparisons use only dates where model predictions were generated out of sample.")

with tabs[6]:
    st.subheader("Robustness and multiple-testing controls")
    if not st.session_state.results:
        st.info("Train a model first to run robustness checks.")
    else:
        chosen = st.selectbox("Model for robustness checks", list(st.session_state.results), key="robust_model")
        result = st.session_state.results[chosen]
        preds = result["preds"]
        st.subheader("Transaction cost sensitivity")
        sensitivity = []
        cost_cases = list(dict.fromkeys([(commission_bps, slippage_bps), (0, 0), (5, 5), (10, 10), (50, 50)]))
        for test_commission, test_slippage in cost_cases:
            test = cached_backtest(panel, preds, result["params"]["h"], mode, k,
                min_positions, sign_filter, rebalance_every, execution,
                test_commission, test_slippage, borrow_bps, capital)
            cost_metrics = core.perf_stats(test["returns"], rf)
            sensitivity.append({"Commission bps/side": test_commission,
                "Slippage bps/side": test_slippage,
                "CAGR": cost_metrics.get("CAGR"), "Sharpe": cost_metrics.get("Sharpe")})
            cost_sharpe = (test["returns"] - rf / 252)
            cost_sharpe = float(cost_sharpe.mean() / cost_sharpe.std(ddof=1)) if len(cost_sharpe) > 1 and cost_sharpe.std(ddof=1) else 0.0
            training_hash = repr(sorted(result.get("settings", {}).items()))
            cost_config = repr((mode, k, min_positions, sign_filter, rebalance_every,
                                execution, test_commission, test_slippage,
                                borrow_bps, capital))
            st.session_state.trials[(chosen, training_hash, cost_config)] = {"sharpe": cost_sharpe, "trained_at": result["trained_at"]}
        st.dataframe(pd.DataFrame(sensitivity), width="stretch", hide_index=True)
        n_trials = len(st.session_state.trials)
        c1, c2 = st.columns([2, 1])
        extra_trials = c1.number_input("Additional trials run outside this app", min_value=0, value=int(st.session_state.get("extra_trials", 0)), step=1)
        st.session_state.extra_trials = int(extra_trials)
        if c2.button("Reset extra trial count"):
            st.session_state.extra_trials = 0
            st.rerun()
        total_trials = n_trials + int(extra_trials)
        st.caption(f"Tracked distinct model/strategy configurations: {n_trials} · Counted trials: {total_trials}")
        backtest_result = cached_backtest(panel, preds, result["params"]["h"], mode, k,
            min_positions, sign_filter, rebalance_every, execution,
            commission_bps, slippage_bps, borrow_bps, capital)
        dsr = core.deflated_sharpe(backtest_result["returns"], total_trials,
            [v["sharpe"] for v in st.session_state.trials.values()], rf)
        years_oos = len(backtest_result["returns"]) / 252
        st.metric("Out-of-sample strategy length", f"{years_oos:.1f} years")
        if total_trials > 45:
            st.warning("More than 45 strategy trials have been considered; the estimated best Sharpe may be inflated by model selection.")
        elif total_trials > 7 and years_oos < 5:
            st.warning("The trial count is high relative to the out-of-sample history; treat the selected performance as less reliable.")
        if np.isfinite(dsr.get("dsr", np.nan)):
            st.metric("Deflated Sharpe Ratio", f"{dsr['dsr']:.3f}", help="Probability the selected strategy's Sharpe exceeds the multiple-testing benchmark.")
            if dsr["dsr"] < 0.95: st.warning("DSR below 0.95: performance may reflect multiple testing rather than a robust edge.")
            else: st.success("DSR is at least 0.95 under the current trial count.")
        else:
            st.info(dsr.get("message", "Not enough data for DSR."))
        robust_nsei = raw_prices.get("^NSEI", pd.DataFrame())
        nsei_close = robust_nsei["Close"] if not robust_nsei.empty and "Close" in robust_nsei else pd.Series(dtype=float)
        yearly, regimes = core.subperiod_stats(backtest_result["returns"], nsei_close, rf)
        st.subheader("Sub-period performance")
        st.write("By calendar year")
        st.dataframe(yearly, width="stretch")
        st.write("By Nifty volatility regime")
        st.dataframe(regimes, width="stretch")
        st.subheader("Ridge/Lasso alpha sweep")
        sweep_model = st.selectbox("Regularized model", ["Ridge", "Lasso"])
        if st.button("Run alpha sweep"):
            alphas = [1, 10, 100, 1000] if sweep_model == "Ridge" else [1e-6, 1e-5, 3e-5, 1e-4, 3e-4]
            try:
                def record_sweep_trial(alpha, sweep_result):
                    sweep_bt = cached_backtest(panel, sweep_result["preds"], horizon, mode, k,
                        min_positions, sign_filter, rebalance_every, execution,
                        commission_bps, slippage_bps, borrow_bps, capital)
                    sweep_excess = sweep_bt["returns"] - rf / 252
                    sweep_sr = float(sweep_excess.mean() / sweep_excess.std(ddof=1)) if len(sweep_excess) > 1 and sweep_excess.std(ddof=1) else 0.0
                    train_hash = repr((sorted(settings.items()), sweep_model, alpha))
                    strategy_hash = repr((mode, k, min_positions, sign_filter, rebalance_every,
                                          execution, commission_bps, slippage_bps, borrow_bps, capital))
                    st.session_state.trials[(sweep_model, train_hash, strategy_hash)] = {"sharpe": sweep_sr, "trained_at": sweep_result["trained_at"]}
                st.session_state.alpha_sweep = core.alpha_sweep(panel, feature_cols, sweep_model,
                    horizon, alphas, window=window, rolling_days=int(rolling_days),
                    min_train_days=int(min_train), retrain_every=int(retrain_every),
                    ridge_alpha=ridge_alpha, lasso_alpha=lasso_alpha, autotune=False,
                    rank_features=rank_features, winsorise=winsorise,
                    on_trial=record_sweep_trial)
            except Exception as exc:
                st.error(f"Alpha sweep failed: {exc}")
        if "alpha_sweep" in st.session_state:
            st.dataframe(st.session_state.alpha_sweep, width="stretch", hide_index=True)
            st.plotly_chart(px.line(st.session_state.alpha_sweep, x="alpha", y="mean_ic", markers=True, log_x=True, title="Walk-forward IC by regularization strength"), width="stretch")

st.divider()
st.caption("Educational use only. Historical results do not guarantee future performance; transaction costs, liquidity, survivorship, and market regimes affect realized results.")
