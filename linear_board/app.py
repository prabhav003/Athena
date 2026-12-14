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
def cached_panel(raw, industry_items):
    return core.build_panel(raw, pd.Series(dict(industry_items)), min_obs=504)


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
    refresh = st.button("Refresh price data", type="primary", use_container_width=True)
    st.divider()
    st.header("Training")
    horizon = st.selectbox("Target holding period", core.HORIZONS, index=1, format_func=lambda x: f"{x} trading day" + ("s" if x > 1 else ""))
    window = st.selectbox("Training window", ["expanding", "rolling"])
    rolling_days = st.number_input("Rolling window (days)", 126, 2520, 504, 21, disabled=window != "rolling")
    min_train = st.number_input("Minimum training history", 126, 2520, 504, 21)
    retrain_every = st.number_input("Retrain every (days)", 1, 252, 21, 1)
    ridge_alpha = st.select_slider("Ridge alpha", options=[1, 10, 100, 1000, 10000], value=100)
    lasso_alpha = st.select_slider("Lasso alpha", options=[1e-6, 1e-5, 3e-5, 1e-4, 3e-4], value=1e-4, format_func=lambda x: f"{x:g}")
    autotune = st.checkbox("Auto tune Ridge and Lasso", value=False)
    st.divider()
    st.header("Strategy")
    mode = st.selectbox("Portfolio", ["Long-only", "Long-short"])
    max_k = min(15, top_n) if mode == "Long-only" else max(1, top_n // 2)
    k = st.select_slider("Names per leg", options=list(range(1, max_k + 1)), value=min(5, max_k))
    execution = st.selectbox("Execution", ["Next-day open", "Same-day close"])
    cost_bps = st.slider("Trading cost (bps per side)", 0, 100, 10)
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
    panel, feature_cols, dropped = cached_panel(equity_raw, tuple(universe.industry.items()))
except Exception as exc:
    st.error(f"Could not prepare price features: {exc}")
    st.stop()
panel = core.add_liquid(panel, top_n)

if failed:
    st.warning(f"Price downloads failed for {len(failed)} ticker(s): {', '.join(failed[:12])}" + (" …" if len(failed) > 12 else ""))

tabs = st.tabs(["Data", "Features", "Models & IC", "Strategy", "Compare", "Latest signals"])

with tabs[0]:
    st.subheader("Universe and price coverage")
    a, b, c, d = st.columns(4)
    a.metric("Universe", len(universe)); b.metric("Downloaded", len(equity_raw)); c.metric("Usable history", panel.index.get_level_values("ticker").nunique()); d.metric("Dropped (< 504 days)", len(dropped))
    display = universe.copy()
    counts = panel.groupby(level="ticker").size().rename("observations")
    display = display.join(counts).join(pd.Series(dropped, name="drop_reason"))
    st.dataframe(display.reset_index(drop=True), use_container_width=True, hide_index=True)
    if dropped:
        with st.expander("Dropped tickers and reasons"):
            st.dataframe(pd.Series(dropped, name="reason").rename_axis("ticker").reset_index(), use_container_width=True, hide_index=True)
    st.caption(f"Local cache: `{DATA_DIR.relative_to(ROOT)}/prices.parquet` and `meta.json`. Cached prices load on startup; use Refresh price data to replace them.")

with tabs[1]:
    st.subheader("Feature inspection")
    ticker = st.selectbox("Ticker", options=sorted(panel.index.get_level_values("ticker").unique()), format_func=lambda t: f"{universe.loc[t, 'company']} ({t})")
    one = panel.xs(ticker, level="ticker").sort_index()
    n1, n2, n3 = st.columns(3)
    n1.metric("Price rows", len(one)); n2.metric("Current liquidity rank", int(one.liq_rank.dropna().iloc[-1]) if one.liq_rank.notna().any() else "—"); n3.metric("Industry", universe.loc[ticker, "industry"])
    st.plotly_chart(px.line(one.reset_index(), x="date", y="adj_close", title="Adjusted close"), use_container_width=True)
    st.plotly_chart(px.line(one.reset_index(), x="date", y="rsi", title="RSI (Wilder 14)").add_hline(y=30, line_dash="dash").add_hline(y=70, line_dash="dash"), use_container_width=True)
    st.caption("Feature previews use only information available through each date. Rolling features are not backfilled.")
    st.dataframe(one[feature_cols + [f"target_{horizon}d", "tv21", "liq_rank", "liquid"]].tail(30), use_container_width=True)

settings = {"start": str(start), "top_n": top_n, "h": horizon, "window": window,
            "rolling_days": rolling_days, "min_train_days": min_train,
            "retrain_every": retrain_every, "ridge_alpha": ridge_alpha,
            "lasso_alpha": lasso_alpha, "autotune": autotune}
if "results" not in st.session_state: st.session_state.results = {}

with tabs[2]:
    st.subheader("Walk-forward model training")
    st.write("A target horizon embargo separates each training window from its prediction block. Scaling is fit on the training rows only.")
    st.caption(f"Eligible feature columns: {len(feature_cols)} · Liquid universe: top {top_n} per date · Target: {horizon} day(s)")
    bcols = st.columns(5)
    train_choices = ["OLS", "LR", "Ridge", "Lasso"]
    clicked = [bcols[i].button(f"Train {name}", use_container_width=True) for i, name in enumerate(train_choices)]
    clicked.append(bcols[4].button("Train all", type="primary", use_container_width=True))
    to_train = train_choices if clicked[-1] else [name for name, click in zip(train_choices, clicked) if click]
    if to_train:
        for name in to_train:
            bar = st.progress(0, text=f"Training {name}…")
            try:
                result = core.walk_forward(panel, feature_cols, name, horizon, window, int(rolling_days), int(min_train), int(retrain_every), ridge_alpha, lasso_alpha, autotune, progress_cb=lambda p: bar.progress(min(int(p*100), 100), text=f"Training {name}: {int(p*100)}%"))
                result["settings"] = dict(settings)
                st.session_state.results[name] = result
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
            metric_rows.append({"Model": name, "Mean IC": m.get("mean_ic"), "Median IC": m.get("median_ic"), "IC IR": m.get("ic_ir"), "IC t-stat": m.get("ic_t"), "RMSE": m.get("rmse"), "R²": m.get("r2"), "Direction accuracy": m.get("directional_accuracy"), "Predictions": m.get("n")})
        st.dataframe(pd.DataFrame(metric_rows).set_index("Model"), use_container_width=True)
        model_name = st.selectbox("Inspect trained model", list(results))
        result = results[model_name]
        model_h = result["params"]["h"]
        predictions = result["preds"]
        ic = core.ic_series(predictions).dropna()
        if model_h > 1: ic = ic.iloc[::model_h]
        col1, col2 = st.columns(2)
        col1.plotly_chart(px.histogram(ic, nbins=40, title="Daily cross-sectional information coefficient"), use_container_width=True)
        col2.plotly_chart(px.line(ic.rename("IC").reset_index(), x="date", y="IC", title="IC through time"), use_container_width=True)
        qr = core.quantile_returns(panel, predictions, model_h)
        if not qr.empty:
            st.plotly_chart(px.line(qr.mean().rename_axis("Prediction quintile").rename("Forward return").reset_index(), x="Prediction quintile", y="Forward return", title="Mean target return by prediction quintile"), use_container_width=True)
        st.subheader("Coefficient paths")
        coef = result["coefs"]
        if not coef.empty:
            top_features = coef.iloc[-1].abs().nlargest(15).index
            latest_coef = coef.iloc[-1][top_features].rename_axis("Feature").rename("Coefficient").reset_index()
            st.plotly_chart(px.bar(latest_coef.sort_values("Coefficient"), x="Coefficient", y="Feature", orientation="h", title="Latest fitted coefficients (largest absolute values)"), use_container_width=True)
            selected_features = st.multiselect("Features to plot", feature_cols, default=list(coef.abs().mean().nlargest(8).index))
            if selected_features:
                plot_coef = coef[selected_features].rename_axis("model_date").reset_index().melt("model_date", var_name="feature", value_name="coefficient")
                st.plotly_chart(px.line(plot_coef, x="model_date", y="coefficient", color="feature"), use_container_width=True)
            st.dataframe(result["retrains"].tail(50), use_container_width=True, hide_index=True)
        st.subheader("OLS diagnostics")
        diag = core.ols_diagnostics(panel, feature_cols, model_h)
        if diag:
            ds = st.columns(5)
            ds[0].metric("R²", f"{diag['r2']:.4f}"); ds[1].metric("F-test p", f"{diag['f_pvalue']:.3g}"); ds[2].metric("Jarque–Bera p", f"{diag['jb_pvalue']:.3g}"); ds[3].metric("Durbin–Watson", f"{diag['durbin_watson']:.3f}"); ds[4].metric("Rows", f"{diag['nobs']:,}")
            with st.expander("Full OLS summary"):
                st.text(diag["summary"])
            residual_col, acf_col = st.columns(2)
            residual_col.plotly_chart(px.histogram(diag["residuals"], nbins=50, title="In-sample OLS residual distribution"), use_container_width=True)
            acf_col.plotly_chart(px.bar(diag["acf"].rename_axis("Lag").rename("Autocorrelation").reset_index(), x="Lag", y="Autocorrelation", title="Residual autocorrelation"), use_container_width=True)
    else:
        st.info("Train a model to view out-of-sample metrics and charts.")

with tabs[3]:
    st.subheader("Out-of-sample strategy")
    if not st.session_state.results:
        st.info("Train at least one model first.")
    else:
        chosen = st.selectbox("Model", list(st.session_state.results), key="strategy_model")
        preds = st.session_state.results[chosen]["preds"]
        bt = core.backtest(panel, preds, st.session_state.results[chosen]["params"]["h"], mode, k, cost_bps, execution)
        nsei = raw_prices.get("^NSEI", pd.DataFrame())
        nsei_col = "Open" if execution == "Next-day open" else "Close"
        nsei_returns = nsei[nsei_col].pct_change().rename("Nifty 50") if not nsei.empty and nsei_col in nsei else None
        benchmark = core.benchmarks(panel, preds, st.session_state.results[chosen]["params"]["h"], execution, nsei=nsei_returns)
        traces = [go.Scatter(x=bt["equity"].index, y=bt["equity"], name="Net strategy"),
                  go.Scatter(x=bt["gross_equity"].index, y=bt["gross_equity"], name="Gross strategy"),
                  go.Scatter(x=(1 + benchmark["equal_weight"].fillna(0)).cumprod().index,
                             y=(1 + benchmark["equal_weight"].fillna(0)).cumprod(), name="Equal-weight universe")]
        if nsei_returns is not None:
            nifty_curve = (1 + nsei_returns.reindex(bt["equity"].index).fillna(0)).cumprod()
            traces.append(go.Scatter(x=nifty_curve.index, y=nifty_curve, name="Nifty 50 buy-and-hold"))
        st.plotly_chart(go.Figure(traces).update_layout(title="Daily out-of-sample strategy and benchmarks", yaxis_title="Growth of ₹1"), use_container_width=True)
        stats = core.perf_stats(bt["net"], rf, nsei_returns)
        stat_cols = st.columns(min(len(stats), 6))
        for i, (key, val) in enumerate(stats.items()):
            stat_cols[i % len(stat_cols)].metric(key, f"{val:.3f}" if isinstance(val, (float, np.floating)) and np.isfinite(val) else str(val))
        st.dataframe(bt["periods"].tail(100), use_container_width=True, hide_index=True)
        st.caption("Costs are charged on entry turnover. Price returns use the selected execution convention; final open positions are valued at the last available date.")

with tabs[4]:
    st.subheader("Compare trained models")
    if not st.session_state.results:
        st.info("Train models to compare their out-of-sample predictions.")
    else:
        choices = st.multiselect("Models", list(st.session_state.results), default=list(st.session_state.results))
        rows = []
        for name in choices:
            r = st.session_state.results[name]
            m = core.pred_metrics(r["preds"], r["params"]["h"])
            rows.append({"Model": name, **{k: v for k, v in m.items() if k != "ic_series"}})
        if rows:
            st.dataframe(pd.DataFrame(rows).set_index("Model"), use_container_width=True)
            series = []
            for name in choices:
                s = core.ic_series(st.session_state.results[name]["preds"]).rename(name)
                series.append(s)
            st.plotly_chart(px.line(pd.concat(series, axis=1).reset_index(), x="date", y=choices, title="Out-of-sample IC comparison"), use_container_width=True)
            st.caption("All charts and comparisons use only dates where model predictions were generated out of sample.")

with tabs[5]:
    st.subheader("Latest model signals")
    if not st.session_state.results:
        st.info("Train a model first to see its current signals.")
    else:
        name = st.selectbox("Model", list(st.session_state.results), key="signals_model")
        result = st.session_state.results[name]
        latest_date = result["preds"].index.get_level_values("date").max()
        signals = result["preds"].xs(latest_date, level="date").sort_values("pred", ascending=False)
        signals = signals.join(universe[["company", "industry"]])
        latest_features = panel.xs(latest_date, level="date")[["tv21", "rsi"]]
        signals = signals.join(latest_features, how="left")
        signals["suggested_weight_long_only"] = 0.0
        signals.iloc[:k, signals.columns.get_loc("suggested_weight_long_only")] = 1 / max(min(k, len(signals)), 1)
        st.metric("Latest prediction date", pd.Timestamp(latest_date).strftime("%Y-%m-%d"))
        st.caption("Signals rank model predictions. They are analytical outputs, not investment advice.")
        st.dataframe(signals, use_container_width=True)

st.divider()
st.caption("Educational use only. Historical results do not guarantee future performance; transaction costs, liquidity, survivorship, and market regimes affect realized results.")
