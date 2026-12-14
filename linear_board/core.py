"""Data, feature, modeling, and backtest logic for the Nifty 50 dashboard."""
from __future__ import annotations

from pathlib import Path
import json
import re
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso


HORIZONS = [1, 5, 10, 21]
RETURN_LAGS = [1, 5, 10, 21, 42, 63]
TARGETS = ["OLS", "LR", "Ridge", "Lasso"]


def _clean_industry(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")


def load_universe(csv_path: str | Path) -> pd.DataFrame:
    """Read the supplied NSE constituents CSV and normalize its symbols."""
    source = pd.read_csv(csv_path)
    needed = {"Company Name", "Industry", "Symbol", "Series", "ISIN Code"}
    missing = sorted(needed - set(source.columns))
    if missing:
        raise ValueError(f"CSV is missing required columns: {', '.join(missing)}")
    frame = source.loc[:, ["Company Name", "Industry", "Symbol", "Series", "ISIN Code"]].copy()
    for col in frame:
        frame[col] = frame[col].astype("string").str.strip()
    frame = frame[(frame["Symbol"].notna()) & (frame["Symbol"] != "")]
    frame = frame[frame["Series"].str.upper() == "EQ"]
    frame["ticker"] = frame["Symbol"].str.upper().str.strip() + ".NS"
    frame["company"] = frame["Company Name"]
    frame["industry"] = frame["Industry"].map(_clean_industry)
    frame = frame.drop_duplicates("ticker").set_index("ticker", drop=False)
    return frame[["ticker", "company", "industry", "Symbol", "ISIN Code"]]


def _normalize_downloaded(frame: pd.DataFrame) -> pd.DataFrame:
    if frame is None or frame.empty:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Adj Close", "Volume"])
    frame = frame.copy()
    if isinstance(frame.columns, pd.MultiIndex):
        field_names = {"open", "high", "low", "close", "adj close", "volume"}
        field_level = next((i for i in range(frame.columns.nlevels)
                            if len(field_names & {str(x).lower() for x in frame.columns.get_level_values(i)}) >= 3), 0)
        frame.columns = frame.columns.get_level_values(field_level)
    frame.columns = [str(c).title() if str(c).lower() != "adj close" else "Adj Close" for c in frame.columns]
    aliases = {"Adjclose": "Adj Close"}
    frame = frame.rename(columns=aliases)
    required = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
    for col in required:
        if col not in frame:
            frame[col] = frame["Close"] if col == "Adj Close" and "Close" in frame else np.nan
    frame = frame[required].apply(pd.to_numeric, errors="coerce")
    frame.index = pd.to_datetime(frame.index).tz_localize(None).normalize()
    frame.index.name = "date"
    return frame[~frame.index.duplicated(keep="last")].sort_index()


def download_prices(tickers, start, end, cache_dir, refresh=False):
    """Download cached daily OHLCV data; end is exclusive."""
    import yfinance as yf

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    data_path, meta_path = cache_dir / "prices.parquet", cache_dir / "meta.json"
    start = str(pd.Timestamp(start).date())
    end = str(pd.Timestamp(end).date())
    cache = {}
    meta = {}
    if not refresh and data_path.exists() and meta_path.exists():
        try:
            flat = pd.read_parquet(data_path)
            cache = {t: _normalize_downloaded(g.set_index("date")) for t, g in flat.groupby("ticker")}
            meta = json.loads(meta_path.read_text())
            if meta.get("start") != start or meta.get("end") != end:
                cache = {}
        except Exception:
            cache = {}
    wanted = list(dict.fromkeys(tickers))
    missing = [t for t in wanted if t not in cache or cache[t].empty]
    failed = []
    if missing:
        try:
            downloaded = yf.download(missing, start=start, end=end, auto_adjust=False,
                                     group_by="ticker", progress=False, threads=True)
        except Exception:
            downloaded = pd.DataFrame()
        for ticker in missing:
            try:
                part = downloaded[ticker] if isinstance(downloaded.columns, pd.MultiIndex) and ticker in downloaded.columns.get_level_values(0) else downloaded
                normalized = _normalize_downloaded(part)
                if normalized.empty or normalized["Close"].notna().sum() == 0:
                    failed.append(ticker)
                else:
                    cache[ticker] = normalized
            except Exception:
                failed.append(ticker)
    result = {t: cache[t].loc[(cache[t].index >= start) & (cache[t].index < end)].copy()
              for t in wanted if t in cache}
    if result:
        pieces = []
        for ticker, frame in result.items():
            part = frame.copy(); part.insert(0, "ticker", ticker); part.insert(0, "date", part.index)
            pieces.append(part.reset_index(drop=True))
        pd.concat(pieces, ignore_index=True).to_parquet(data_path, index=False)
        meta_path.write_text(json.dumps({"start": start, "end": end, "updated_at": pd.Timestamp.utcnow().isoformat()}))
    return result, failed


def _wilder(values: pd.Series, n: int) -> pd.Series:
    return values.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def _winsorized_daily_return(close: pd.Series, lag: int) -> pd.Series:
    raw = close.pct_change(lag)
    low = raw.expanding(min_periods=252).quantile(0.0001).shift(1)
    high = raw.expanding(min_periods=252).quantile(0.9999).shift(1)
    clipped = raw.clip(lower=low, upper=high)
    return (1 + clipped).pow(1 / lag) - 1


def build_panel(raw: dict, industries: pd.Series, min_obs=504):
    """Construct an adjusted-price feature panel and forward-return targets."""
    rows, dropped = [], {}
    industry_map = industries.to_dict()
    for ticker, prices in raw.items():
        p = _normalize_downloaded(prices)
        p = p.dropna(subset=["Open", "High", "Low", "Close", "Adj Close"])
        if p["Close"].notna().sum() < min_obs:
            dropped[ticker] = "fewer than 504 observations"
            continue
        factor = p["Adj Close"] / p["Close"].replace(0, np.nan)
        x = pd.DataFrame(index=p.index)
        x["open"], x["high"], x["low"], x["close"] = p["Open"], p["High"], p["Low"], p["Close"]
        x["adj_open"], x["adj_high"], x["adj_low"] = p["Open"] * factor, p["High"] * factor, p["Low"] * factor
        x["adj_close"], x["volume"] = p["Adj Close"], p["Volume"]
        delta = x["adj_close"].diff()
        gain, loss = delta.clip(lower=0), -delta.clip(upper=0)
        rs = _wilder(gain, 14) / _wilder(loss, 14).replace(0, np.nan)
        x["rsi"] = (100 - 100 / (1 + rs)).where(loss.rolling(14).sum().ne(0), 100)
        mid = x["adj_close"].rolling(20).mean()
        sd = x["adj_close"].rolling(20).std(ddof=0)
        upper, lower = mid + 2 * sd, mid - 2 * sd
        x["bb_high"] = np.log1p(((upper - x["adj_close"]) / upper).clip(lower=-0.999999))
        x["bb_low"] = np.log1p(((x["adj_close"] - lower) / x["adj_close"]).clip(lower=-0.999999))
        prev = x["adj_close"].shift(1)
        tr = pd.concat([x["adj_high"] - x["adj_low"], (x["adj_high"] - prev).abs(), (x["adj_low"] - prev).abs()], axis=1).max(axis=1)
        atr = _wilder(tr, 14)
        x["atr"] = (atr - atr.expanding(min_periods=63).mean()) / atr.expanding(min_periods=63).std()
        ema12 = x["adj_close"].ewm(span=12, adjust=False).mean()
        ema26 = x["adj_close"].ewm(span=26, adjust=False).mean()
        x["macd"] = ema12 - ema26
        for lag in RETURN_LAGS:
            x[f"return_{lag}d"] = _winsorized_daily_return(x["adj_close"], lag)
        for lag in [1, 5, 10, 21]:
            for shift in range(1, 6):
                x[f"return_{lag}d_lag{shift}"] = x[f"return_{lag}d"].shift(shift * lag)
        # Include current-day daily and multiweek/month momentum as stated in the feature plan.
        x["traded_value"] = x["close"] * x["volume"]
        x["tv21"] = x["traded_value"].rolling(21, min_periods=21).mean()
        for h in HORIZONS:
            x[f"target_{h}d"] = x[f"return_{h}d"].shift(-h)
        x["industry"] = industry_map.get(ticker, "unknown")
        x["year"], x["month"] = x.index.year, x.index.month
        x["ticker"] = ticker
        rows.append(x)
    if not rows:
        raise ValueError("No ticker has enough usable price history to build the panel.")
    panel = pd.concat(rows).rename_axis("date").reset_index()
    # One-hot features are stable across dates and ticker subsets.
    month = pd.get_dummies(panel["month"], prefix="month", drop_first=True, dtype=float)
    industry = pd.get_dummies(panel["industry"], prefix="ind", drop_first=True, dtype=float)
    panel = pd.concat([panel, month, industry], axis=1)
    panel = panel.set_index(["date", "ticker"]).sort_index()
    feature_cols = ["rsi", "bb_high", "bb_low", "atr", "macd"]
    feature_cols += [f"return_{lag}d" for lag in RETURN_LAGS]
    feature_cols += [f"return_{lag}d_lag{shift}" for lag in [1, 5, 10, 21] for shift in range(1, 6)]
    feature_cols += sorted(month.columns.tolist()) + sorted(industry.columns.tolist())
    return panel, feature_cols, dropped


def add_liquid(panel: pd.DataFrame, top_n: int) -> pd.DataFrame:
    out = panel.copy()
    out["liq_rank"] = out.groupby(level="date")["tv21"].rank(method="first", ascending=False)
    out["liquid"] = out["liq_rank"] <= int(top_n)
    return out


def _make_model(model, ridge_alpha, lasso_alpha):
    if hasattr(model, "fit"):
        return model
    key = str(model).lower()
    if key == "ols":
        import statsmodels.api as sm
        return sm.OLS
    if key in ("lr", "linear regression", "linear"):
        return LinearRegression()
    if key == "ridge":
        return Ridge(alpha=ridge_alpha)
    if key == "lasso":
        return Lasso(alpha=lasso_alpha, max_iter=10000, tol=1e-4, selection="random", random_state=42)
    raise ValueError(f"Unknown model: {model}")


def walk_forward(panel, feature_cols, model, h, window="expanding", rolling_days=252,
                 min_train_days=504, retrain_every=21, ridge_alpha=1.0,
                 lasso_alpha=1e-4, autotune=False, progress_cb=None):
    """Refit chronologically with an h-session embargo before each test block."""
    if int(min_train_days) < 126 or int(retrain_every) < 1:
        raise ValueError("Training window must be at least 126 days and retraining at least every day.")
    target = f"target_{h}d"
    need = list(feature_cols) + [target, "liquid"]
    valid = panel.loc[panel["liquid"], need].replace([np.inf, -np.inf], np.nan).dropna(subset=list(feature_cols))
    dates = pd.DatetimeIndex(valid.index.get_level_values("date").unique()).sort_values()
    i0 = int(min_train_days) + int(h)
    if len(dates) <= i0:
        raise ValueError(f"Need at least {i0 + 1} eligible dates; found {len(dates)}.")
    model_name = str(model).upper() if isinstance(model, str) else model.__class__.__name__
    pred_rows, coef_rows, retrains = [], [], []
    blocks = list(range(i0, len(dates), int(retrain_every)))
    for bi, i in enumerate(blocks):
        last = i - int(h)
        first = 0 if window == "expanding" else max(0, last - int(rolling_days) + 1)
        train_dates = dates[first:last + 1]
        train = valid.loc[valid.index.get_level_values("date").isin(train_dates)]
        train = train.dropna(subset=[target])
        if train.empty or train.index.get_level_values("date").nunique() < 2:
            continue
        scaler = StandardScaler()
        X = scaler.fit_transform(train[feature_cols].astype(float))
        y = train[target].astype(float).to_numpy()
        alpha = ridge_alpha if str(model).lower() == "ridge" else lasso_alpha if str(model).lower() == "lasso" else np.nan
        if autotune and str(model).lower() in ("ridge", "lasso"):
            candidates = [1, 10, 100, 1000] if str(model).lower() == "ridge" else [1e-6, 1e-5, 3e-5, 1e-4, 3e-4]
            train_dates_unique = pd.DatetimeIndex(train.index.get_level_values("date").unique()).sort_values()
            validation_dates = train_dates_unique[-63:]
            fit_dates = train_dates_unique[:-63 - int(h)]
            if len(fit_dates) >= 63 and len(validation_dates):
                fit_rows = train.loc[train.index.get_level_values("date").isin(fit_dates)]
                val_rows = train.loc[train.index.get_level_values("date").isin(validation_dates)]
                cv_scaler = StandardScaler().fit(fit_rows[feature_cols].astype(float))
                x_fit = cv_scaler.transform(fit_rows[feature_cols].astype(float))
                x_val = cv_scaler.transform(val_rows[feature_cols].astype(float))
                y_fit, y_val = fit_rows[target].astype(float).to_numpy(), val_rows[target].astype(float).to_numpy()
                scores = []
                for candidate in candidates:
                    candidate_model = Ridge(alpha=candidate) if str(model).lower() == "ridge" else Lasso(alpha=candidate, max_iter=10000, tol=1e-4, selection="random", random_state=42)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        candidate_model.fit(x_fit, y_fit)
                    scores.append(np.mean((candidate_model.predict(x_val) - y_val) ** 2))
                alpha = float(candidates[int(np.argmin(scores))])
            estimator = Ridge(alpha=alpha) if str(model).lower() == "ridge" else Lasso(alpha=alpha, max_iter=10000, tol=1e-4, selection="random", random_state=42)
            # CV chooses alpha only. Refit the chosen estimator on the complete
            # causal training window before recording coefficients or predicting.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                estimator.fit(X, y)
        elif str(model).lower() == "ols":
            import statsmodels.api as sm
            estimator = sm.OLS(y, sm.add_constant(X)).fit()
        else:
            estimator = _make_model(model, alpha if str(model).lower() == "ridge" else ridge_alpha,
                                    alpha if str(model).lower() == "lasso" else lasso_alpha)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                estimator.fit(X, y)
        coefs = np.asarray(estimator.params[1:] if str(model).lower() == "ols" else estimator.coef_).reshape(-1)
        coef_rows.append(pd.Series(coefs, index=feature_cols, name=dates[i]))
        retrains.append({"model_date": dates[i], "train_start": dates[first],
                         "train_end": dates[last], "n_train": len(train), "alpha": alpha})
        for d in dates[i:min(i + int(retrain_every), len(dates))]:
            block = valid.loc[valid.index.get_level_values("date") == d]
            if block.empty:
                continue
            scaled = scaler.transform(block[feature_cols].astype(float))
            predictions = estimator.predict(sm.add_constant(scaled, has_constant="add")) if str(model).lower() == "ols" else estimator.predict(scaled)
            for idx, pred in zip(block.index, predictions):
                pred_rows.append({"date": idx[0], "ticker": idx[1], "pred": float(pred),
                                  "actual": block.loc[idx, target], "model_date": dates[i]})
        if progress_cb:
            progress_cb((bi + 1) / max(len(blocks), 1))
    if not pred_rows:
        raise ValueError("No walk-forward predictions were produced.")
    preds = pd.DataFrame(pred_rows).set_index(["date", "ticker"]).sort_index()
    return {"preds": preds, "coefs": pd.DataFrame(coef_rows), "retrains": pd.DataFrame(retrains),
            "params": {"model": model_name, "h": h, "window": window, "rolling_days": rolling_days,
                       "min_train_days": min_train_days, "retrain_every": retrain_every,
                       "ridge_alpha": ridge_alpha, "lasso_alpha": lasso_alpha, "autotune": autotune},
            "trained_at": pd.Timestamp.now().isoformat()}


def ic_series(preds):
    return preds.groupby(level="date").apply(lambda g: g["pred"].corr(g["actual"], method="spearman"))


def pred_metrics(preds, h):
    p = preds.dropna(subset=["actual", "pred"])
    if p.empty:
        return {"n": 0}
    ic = ic_series(p).dropna()
    if h > 1:
        ic = ic.iloc[::h]
    err = p.actual - p.pred
    denom = ((p.actual - p.actual.mean()) ** 2).sum()
    return {"n": len(p), "mean_ic": ic.mean(), "median_ic": ic.median(),
            "ic_ir": ic.mean() / ic.std() if ic.std() else np.nan,
            "ic_t": ic.mean() / (ic.std() / np.sqrt(len(ic))) if len(ic) > 1 and ic.std() else np.nan,
            "rmse": np.sqrt(np.mean(err ** 2)), "mae": np.mean(np.abs(err)),
            "r2": 1 - np.sum(err ** 2) / denom if denom else np.nan,
            "directional_accuracy": (np.sign(p.pred) == np.sign(p.actual)).mean(), "ic_series": ic}


def quantile_returns(panel, preds, h):
    joined = preds.join(panel[[f"target_{h}d"]], how="left")
    joined = joined.dropna(subset=["pred", f"target_{h}d"])
    joined["quantile"] = joined.groupby(level="date")["pred"].transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False, duplicates="drop") + 1 if s.nunique() >= 5 else np.nan)
    return joined.groupby([joined.index.get_level_values("date"), "quantile"])[f"target_{h}d"].mean().unstack("quantile")


def ols_diagnostics(panel, feature_cols, h):
    import statsmodels.api as sm
    from statsmodels.stats.stattools import jarque_bera, durbin_watson
    from statsmodels.tsa.stattools import acf
    subset = panel.loc[panel.liquid].dropna(subset=list(feature_cols) + [f"target_{h}d"])
    if subset.empty:
        return {}
    scaler = StandardScaler(); X = scaler.fit_transform(subset[feature_cols].astype(float))
    fit = sm.OLS(subset[f"target_{h}d"], sm.add_constant(X)).fit()
    jb = jarque_bera(fit.resid)
    return {"summary": fit.summary(), "r2": fit.rsquared, "f_pvalue": fit.f_pvalue,
            "nobs": int(fit.nobs), "jarque_bera": jb[0], "jb_pvalue": jb[1],
            "skew": jb[2], "kurtosis": jb[3], "durbin_watson": durbin_watson(fit.resid),
            "residuals": pd.Series(fit.resid), "acf": pd.Series(acf(fit.resid, nlags=10, fft=True), index=range(11)),
            "params": pd.Series(fit.params[1:], index=feature_cols),
            "tvalues": pd.Series(fit.tvalues[1:], index=feature_cols)}


def _signal_weights(preds, mode, k):
    grouped = preds.groupby(level="date")
    weights = {}
    for date, frame in grouped:
        rank = frame.pred.sort_values(ascending=False, kind="stable")
        symbols = list(rank.index.get_level_values("ticker"))
        if mode == "Long-only":
            selected = symbols[:min(k, len(symbols))]
            weights[date] = pd.Series(1 / len(selected), index=selected) if selected else pd.Series(dtype=float)
        else:
            count = min(k, len(symbols) // 2)
            w = pd.Series(0.0, index=symbols)
            if count:
                w.loc[symbols[:count]] = 1 / (2 * count)
                w.loc[symbols[-count:]] = -1 / (2 * count)
            weights[date] = w[w != 0]
    return weights


def backtest(panel, preds, h, mode="Long-only", k=5, cost_bps=10, execution="Next-day open"):
    """Rebalance every h sessions, apply trading costs, and mark NAV daily."""
    price_col = "adj_open" if execution == "Next-day open" else "adj_close"
    px = panel[price_col].unstack("ticker").sort_index()
    sessions = px.index
    signal_dates = pd.DatetimeIndex(sorted(preds.index.get_level_values("date").unique()))
    rebalance = list(signal_dates[::max(int(h), 1)])
    desired = _signal_weights(preds, mode, int(k))
    schedule, prior = {}, pd.Series(dtype=float)
    weights_out, periods = [], []
    for signal_date in rebalance:
        if signal_date not in desired or signal_date not in sessions:
            continue
        entry_pos = sessions.get_loc(signal_date) + (1 if execution == "Next-day open" else 0)
        if entry_pos >= len(sessions):
            continue
        entry = sessions[entry_pos]
        w = desired[signal_date]
        common = [t for t in w.index if t in px and pd.notna(px.loc[entry, t]) and px.loc[entry, t] != 0]
        if not common:
            continue
        w = w.loc[common]
        if mode == "Long-only":
            w = w / w.sum()
        turnover = (w.reindex(w.index.union(prior.index), fill_value=0) - prior.reindex(w.index.union(prior.index), fill_value=0)).abs().sum()
        cost = float(cost_bps) / 10000 * turnover
        schedule[entry] = (w, cost, signal_date, turnover)
        weights_out.append(w.rename(signal_date))
        prior = w
    if len(schedule) < 2:
        empty = pd.Series(dtype=float)
        return {"gross": empty, "net": empty, "equity": empty, "gross_equity": empty,
                "weights": pd.DataFrame(weights_out).fillna(0), "periods": pd.DataFrame(), "mode": mode}
    # The final prediction has no observed exit signal. Drop that holding period.
    terminal_entry = max(schedule)
    schedule.pop(terminal_entry)
    sessions = sessions[(sessions >= min(schedule)) & (sessions <= terminal_entry)]
    px = px.loc[sessions]
    equity, gross_equity = 1.0, 1.0
    gross_rows, net_rows, periods = [], [], []
    holdings = pd.Series(dtype=float)
    active_period = None
    for i, day in enumerate(sessions):
        gross_ret = 0.0
        if i and len(holdings):
            prev = px.iloc[i - 1]
            curr = px.iloc[i]
            valid = holdings.index.intersection(curr.dropna().index).intersection(prev.dropna().index)
            if len(valid):
                gross_ret = float((holdings.loc[valid] * (curr.loc[valid] / prev.loc[valid] - 1)).sum())
        before_net, before_gross = equity, gross_equity
        equity *= max(1 + gross_ret, 0)
        gross_equity *= max(1 + gross_ret, 0)
        if day in schedule:
            w, cost, signal_date, turnover = schedule[day]
            if active_period is not None:
                active_period["exit"] = day
                active_period["gross_return"] = gross_equity / active_period.pop("_gross_start") - 1
                active_period["net_return"] = equity / active_period.pop("_net_start") - 1
                active_period["equity"] = equity
                active_period.pop("_net_pre_cost", None)
                active_period.pop("_gross_pre_entry", None)
                periods.append(active_period)
            before_cost = equity
            equity *= max(1 - cost, 0)
            active_period = {"signal": signal_date, "entry": day, "turnover": turnover, "cost": cost,
                             "_gross_start": gross_equity, "_net_start": before_cost,
                             "_net_pre_cost": before_cost, "_gross_pre_entry": before_gross}
            holdings = w
        gross_rows.append({"date": day, "return": gross_ret})
        net_rows.append({"date": day, "return": equity / before_net - 1 if before_net else 0.0})
    if active_period is not None:
        active_period["exit"] = sessions[-1]
        active_period["equity"] = equity
        active_period["gross_return"] = gross_equity / active_period.pop("_gross_start") - 1
        active_period["net_return"] = equity / active_period.pop("_net_pre_cost") - 1
        active_period.pop("_net_start", None)
        active_period.pop("_gross_pre_entry", None)
        periods.append(active_period)
    gross_s = pd.DataFrame(gross_rows).drop_duplicates("date", keep="last").set_index("date")["return"] if gross_rows else pd.Series(dtype=float)
    net_s = pd.DataFrame(net_rows).drop_duplicates("date", keep="last").set_index("date")["return"] if net_rows else pd.Series(dtype=float)
    return {"gross": gross_s, "net": net_s, "equity": (1 + net_s).cumprod(), "gross_equity": (1 + gross_s).cumprod(),
            "weights": pd.DataFrame(weights_out).fillna(0), "periods": pd.DataFrame(periods), "mode": mode}


def benchmarks(panel, preds, h, execution="Next-day open", start=None, end=None, nsei=None):
    pxcol = "adj_open" if execution == "Next-day open" else "adj_close"
    price = panel[pxcol].unstack("ticker").sort_index()
    dates = pd.DatetimeIndex(sorted(preds.index.get_level_values("date").unique()))
    if start is not None: dates = dates[dates >= pd.Timestamp(start)]
    if end is not None: dates = dates[dates <= pd.Timestamp(end)]
    universe = panel.loc[panel.index.get_level_values("date").isin(dates)].groupby(level="date").size()
    selected = dates[::max(int(h), 1)]
    returns = []
    for i, entry in enumerate(selected[:-1]):
        exit_date = selected[i + 1]
        tickers = panel.loc[entry].index if entry in panel.index.get_level_values("date") else []
        available = [t for t in tickers if t in price and pd.notna(price.loc[entry, t]) and pd.notna(price.loc[exit_date, t])]
        if available:
            returns.append((exit_date, (price.loc[exit_date, available] / price.loc[entry, available] - 1).mean()))
    eq = pd.Series(dict(returns), dtype=float).sort_index()
    return {"equal_weight": eq, "nifty": nsei if nsei is not None else pd.Series(dtype=float), "universe_size": universe}


def perf_stats(daily_returns, rf=0.0, bench_returns=None):
    r = pd.Series(daily_returns).dropna().astype(float)
    if r.empty: return {}
    wealth = (1 + r).cumprod(); years = len(r) / 252
    dd = wealth / wealth.cummax() - 1
    downside = np.minimum(r - rf / 252, 0)
    active = r - pd.Series(bench_returns).reindex(r.index).fillna(0) if bench_returns is not None else None
    cagr = wealth.iloc[-1] ** (1 / years) - 1 if years > 0 and wealth.iloc[-1] > 0 else np.nan
    return {"CAGR": cagr, "Total return": wealth.iloc[-1] - 1,
            "Annualized volatility": r.std() * np.sqrt(252),
            "Sharpe": ((r.mean() - rf / 252) / r.std() * np.sqrt(252)) if r.std() else np.nan,
            "Sortino": ((r.mean() - rf / 252) / np.sqrt(np.mean(downside ** 2)) * np.sqrt(252)) if np.mean(downside ** 2) else np.nan,
            "Max drawdown": dd.min(), "Calmar": cagr / abs(dd.min()) if dd.min() else np.nan,
            "Win rate": (r > 0).mean(), "Observations": len(r),
            "Information ratio": active.mean() / active.std() * np.sqrt(252) if active is not None and active.std() else np.nan}
