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


def _winsorized_daily_return(close: pd.Series, lag: int, winsorise=True) -> pd.Series:
    raw = close.pct_change(lag)
    if winsorise:
        low = raw.expanding(min_periods=252).quantile(0.001).shift(1)
        high = raw.expanding(min_periods=252).quantile(0.999).shift(1)
        clipped = raw.clip(lower=low, upper=high)
    else:
        clipped = raw
    return (1 + clipped).pow(1 / lag) - 1


def build_panel(raw: dict, industries: pd.Series, min_obs=504, winsorise=True):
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
            x[f"return_{lag}d"] = _winsorized_daily_return(x["adj_close"], lag, winsorise=winsorise)
        for lag in [1, 5, 10, 21]:
            for shift in range(1, 6):
                x[f"return_{lag}d_lag{shift}"] = x[f"return_{lag}d"].shift(shift * lag)
        # Include current-day daily and multiweek/month momentum as stated in the feature plan.
        x["traded_value"] = x["close"] * x["volume"]
        x["tv21"] = x["traded_value"].rolling(21, min_periods=21).mean()
        for h in HORIZONS:
            x[f"target_{h}d"] = x[f"return_{h}d"].shift(-h)
            x[f"fwd_{h}d"] = x["adj_close"].shift(-h) / x["adj_close"] - 1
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
                 lasso_alpha=1e-4, autotune=False, rank_features=False,
                 winsorise=True, progress_cb=None):
    """Refit chronologically with an h-session embargo before each test block."""
    if int(min_train_days) < 126 or int(retrain_every) < 1:
        raise ValueError("Training window must be at least 126 days and retraining at least every day.")
    target = f"target_{h}d"
    need = list(feature_cols) + [target, f"fwd_{h}d", "liquid"]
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
        X_train_raw = train[feature_cols].astype(float)
        if rank_features:
            X_train_raw = X_train_raw.groupby(level="date").rank(pct=True) - 0.5
        scaler = StandardScaler()
        X = scaler.fit_transform(X_train_raw)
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
                x_fit_raw, x_val_raw = fit_rows[feature_cols].astype(float), val_rows[feature_cols].astype(float)
                if rank_features:
                    x_fit_raw = x_fit_raw.groupby(level="date").rank(pct=True) - 0.5
                    x_val_raw = x_val_raw.groupby(level="date").rank(pct=True) - 0.5
                cv_scaler = StandardScaler().fit(x_fit_raw)
                x_fit = cv_scaler.transform(x_fit_raw)
                x_val = cv_scaler.transform(x_val_raw)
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
            X_test = block[feature_cols].astype(float)
            if rank_features:
                X_test = X_test.rank(pct=True) - 0.5
            scaled = scaler.transform(X_test)
            predictions = estimator.predict(sm.add_constant(scaled, has_constant="add")) if str(model).lower() == "ols" else estimator.predict(scaled)
            for idx, pred in zip(block.index, predictions):
                pred_rows.append({"date": idx[0], "ticker": idx[1], "pred": float(pred),
                                  "actual": block.loc[idx, target],
                                  "fwd_ret": block.loc[idx, f"fwd_{h}d"], "model_date": dates[i]})
        if progress_cb:
            progress_cb((bi + 1) / max(len(blocks), 1))
    if not pred_rows:
        raise ValueError("No walk-forward predictions were produced.")
    preds = pd.DataFrame(pred_rows).set_index(["date", "ticker"]).sort_index()
    return {"preds": preds, "coefs": pd.DataFrame(coef_rows), "retrains": pd.DataFrame(retrains),
            "params": {"model": model_name, "h": h, "window": window, "rolling_days": rolling_days,
                       "min_train_days": min_train_days, "retrain_every": retrain_every,
                       "ridge_alpha": ridge_alpha, "lasso_alpha": lasso_alpha, "autotune": autotune,
                       "rank_features": rank_features, "winsorise": winsorise},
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
    if "fwd_ret" in p and p.fwd_ret.notna().any():
        pos, neg = p.loc[p.pred > 0, "fwd_ret"].dropna(), p.loc[p.pred < 0, "fwd_ret"].dropna()
        spread_bps = (pos.mean() - neg.mean()) * 10000 if len(pos) and len(neg) else np.nan
    else:
        spread_bps = np.nan
    return {"n": len(p), "mean_ic": ic.mean(), "median_ic": ic.median(),
            "ic_ir": ic.mean() / ic.std() if ic.std() else np.nan,
            "ic_t": ic.mean() / (ic.std() / np.sqrt(len(ic))) if len(ic) > 1 and ic.std() else np.nan,
            "rmse": np.sqrt(np.mean(err ** 2)), "mae": np.mean(np.abs(err)),
            "r2": 1 - np.sum(err ** 2) / denom if denom else np.nan,
            "directional_accuracy": (np.sign(p.pred) == np.sign(p.actual)).mean(),
            "spread_bps": spread_bps, "ic_series": ic}


def oos_monitor(preds, h):
    """Per-date OOS prediction quality and the realized positive/negative spread."""
    rows = []
    for date, group in preds.groupby(level="date"):
        g = group.dropna(subset=["actual", "pred"])
        if g.empty:
            rows.append({"date": date, "ic": np.nan, "rmse": np.nan, "mae": np.nan, "spread_bps": np.nan})
            continue
        pos = g.loc[g.pred > 0, "fwd_ret"].dropna() if "fwd_ret" in g else pd.Series(dtype=float)
        neg = g.loc[g.pred < 0, "fwd_ret"].dropna() if "fwd_ret" in g else pd.Series(dtype=float)
        rows.append({"date": date, "ic": g.pred.corr(g.actual, method="spearman"),
                     "rmse": np.sqrt(np.mean((g.actual - g.pred) ** 2)),
                     "mae": np.mean(np.abs(g.actual - g.pred)),
                     "spread_bps": (pos.mean() - neg.mean()) * 10000 if len(pos) and len(neg) else np.nan})
    return pd.DataFrame(rows).set_index("date").sort_index()


def signal_decay(panel, preds, horizons=HORIZONS):
    rows = []
    for h in horizons:
        fwd = f"fwd_{h}d"
        if fwd not in panel:
            continue
        data = preds[["pred"]].join(panel[[fwd]], how="left").dropna()
        if data.empty:
            continue
        ic = data.groupby(level="date").apply(lambda g: g.pred.corr(g[fwd], method="spearman"))
        spread = data.groupby(level="date").apply(
            lambda g: (g.loc[g.pred > 0, fwd].mean() - g.loc[g.pred < 0, fwd].mean()) * 10000
            if (g.pred > 0).any() and (g.pred < 0).any() else np.nan)
        rows.append({"horizon": h, "mean_ic": ic.mean(), "median_ic": ic.median(),
                     "spread_bps": spread.mean(), "dates": int(ic.notna().sum())})
    return pd.DataFrame(rows).set_index("horizon") if rows else pd.DataFrame()


def alpha_sweep(panel, feature_cols, model, h, alphas, on_trial=None, **wf_kwargs):
    rows = []
    for alpha in alphas:
        kwargs = dict(wf_kwargs)
        if str(model).lower() == "ridge": kwargs["ridge_alpha"] = alpha
        elif str(model).lower() == "lasso": kwargs["lasso_alpha"] = alpha
        else: raise ValueError("Alpha sweep supports Ridge or Lasso only.")
        result = walk_forward(panel, feature_cols, model, h, **kwargs)
        metrics = pred_metrics(result["preds"], h)
        if on_trial is not None:
            on_trial(alpha, result)
        nonzero = int((result["coefs"].abs() > 1e-10).sum(axis=1).mean()) if not result["coefs"].empty else 0
        rows.append({"alpha": alpha, "mean_ic": metrics.get("mean_ic"),
                     "spread_bps": metrics.get("spread_bps"), "n_nonzero": nonzero,
                     "predictions": metrics.get("n", 0)})
    return pd.DataFrame(rows)


def quantile_returns(panel, preds, h):
    joined = preds.join(panel[[f"target_{h}d"]], how="left")
    joined = joined.dropna(subset=["pred", f"target_{h}d"])
    joined["quantile"] = joined.groupby(level="date")["pred"].transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False, duplicates="drop") + 1 if s.nunique() >= 5 else np.nan)
    return joined.groupby([joined.index.get_level_values("date"), "quantile"])[f"target_{h}d"].mean().unstack("quantile")


def ols_diagnostics(panel, feature_cols, h):
    import statsmodels.api as sm
    from statsmodels.stats.stattools import jarque_bera, durbin_watson
    from statsmodels.tsa.stattools import acf
    from statsmodels.stats.diagnostic import het_breuschpagan
    from statsmodels.stats.diagnostic import acorr_ljungbox
    subset = panel.loc[panel.liquid].dropna(subset=list(feature_cols) + [f"target_{h}d"])
    if subset.empty:
        return {}
    scaler = StandardScaler(); X = scaler.fit_transform(subset[feature_cols].astype(float))
    design = sm.add_constant(X)
    fit = sm.OLS(subset[f"target_{h}d"], design).fit(cov_type="HC3")
    jb = jarque_bera(fit.resid)
    bp = het_breuschpagan(fit.resid, design)
    ljung_box = acorr_ljungbox(fit.resid, lags=list(range(1, 11)), return_df=True)
    return {"summary": fit.summary(), "r2": fit.rsquared, "f_pvalue": fit.f_pvalue,
            "nobs": int(fit.nobs), "jarque_bera": jb[0], "jb_pvalue": jb[1],
            "skew": jb[2], "kurtosis": jb[3], "durbin_watson": durbin_watson(fit.resid),
            "bp_lm": bp[0], "bp_pvalue": bp[1], "bp_f": bp[2], "bp_f_pvalue": bp[3],
            "ljung_box": ljung_box,
            "residuals": pd.Series(fit.resid), "acf": pd.Series(acf(fit.resid, nlags=10, fft=True), index=range(11)),
            "params": pd.Series(fit.params[1:], index=feature_cols),
            "tvalues": pd.Series(fit.tvalues[1:], index=feature_cols)}


FMB_FEATURES = ["rsi", "bb_high", "bb_low", "atr", "macd", "return_1d", "return_5d",
                "return_10d", "return_21d", "return_42d", "return_63d"]


def fama_macbeth(panel, h, features=FMB_FEATURES, min_assets=22):
    import statsmodels.api as sm
    available = [c for c in features if c in panel]
    rows = []
    for date, frame in panel.groupby(level="date"):
        data = frame.dropna(subset=available + [f"target_{h}d"])
        if len(data) < min_assets:
            continue
        fit = sm.OLS(data[f"target_{h}d"], sm.add_constant(data[available])).fit()
        rows.append(pd.Series(fit.params, name=date))
    if not rows:
        return pd.DataFrame(columns=["mean", "std", "t_stat", "p_value", "n_dates"])
    coefs = pd.DataFrame(rows)
    result = []
    from scipy.stats import t as student_t
    for feature in coefs.columns:
        values = coefs[feature].dropna()
        se = values.std(ddof=1) / np.sqrt(len(values)) if len(values) > 1 else np.nan
        tstat = values.mean() / se if se and np.isfinite(se) else np.nan
        result.append({"feature": feature, "mean": values.mean(), "std": values.std(ddof=1),
                       "t_stat": tstat, "p_value": 2 * student_t.sf(abs(tstat), len(values)-1) if np.isfinite(tstat) else np.nan,
                       "n_dates": len(values)})
    return pd.DataFrame(result).set_index("feature")


def target_weights(preds, k=5, mode="Long-only", min_positions=3, sign_filter=True,
                   rebalance_every=5):
    pred_dates = pd.DatetimeIndex(sorted(preds.index.get_level_values("date").unique()))
    weights = {}
    for date in pred_dates[::max(int(rebalance_every), 1)]:
        frame = preds.xs(date, level="date").dropna(subset=["pred"]).sort_values("pred", ascending=False)
        if mode == "Long-only":
            long_candidates = frame[frame.pred > 0] if sign_filter else frame
            longs = long_candidates.head(k).index.tolist()
            if len(longs) < min_positions:
                weights[date] = pd.Series(dtype=float)
                continue
            weights[date] = pd.Series(1 / len(longs), index=longs)
        else:
            long_candidates = frame[frame.pred > 0] if sign_filter else frame
            short_candidates = frame[frame.pred < 0] if sign_filter else frame
            longs = long_candidates.head(k).index.tolist()
            shorts = [t for t in short_candidates.tail(k).index.tolist() if t not in longs]
            if len(longs) < min_positions or len(shorts) < min_positions:
                weights[date] = pd.Series(dtype=float)
                continue
            w = pd.Series(1 / len(longs), index=longs)
            w = pd.concat([w, pd.Series(-1 / len(shorts), index=shorts)])
            weights[date] = w
    return weights


def _execution_lag(execution):
    return 0 if str(execution).lower().startswith("same") else 1


def backtest(panel, preds, h=5, mode="Long-only", k=5, min_positions=3,
             sign_filter=True, rebalance_every=5, execution="Next-day open",
             commission_bps=10, slippage_bps=5, borrow_bps=0, capital=1_000_000):
    """Daily event-driven accounting with execution, trading costs and borrow."""
    price_col = "adj_close" if "close" in execution.lower() else "adj_open"
    px = panel[price_col].unstack("ticker").sort_index()
    tv21 = panel["tv21"].unstack("ticker").reindex_like(px)
    sessions = px.index
    signals = target_weights(preds, k, mode, min_positions, sign_filter, rebalance_every)
    exec_schedule = {}
    for signal_date, weights in signals.items():
        if weights.empty or signal_date not in sessions:
            continue
        i = sessions.get_loc(signal_date) + _execution_lag(execution)
        if i < len(sessions):
            exec_schedule[sessions[i]] = (signal_date, weights)
    if not exec_schedule:
        return {"returns": pd.Series(dtype=float), "returns_gross": pd.Series(dtype=float), "equity": pd.Series(dtype=float),
                "equity_gross": pd.Series(dtype=float), "exposure": pd.DataFrame(),
                "trades": pd.DataFrame(), "periods": pd.DataFrame(), "weights": pd.DataFrame(),
                "turnover": pd.Series(dtype=float), "mode": mode}

    def simulate(with_costs):
        cash, positions, last_px = float(capital), {}, {}
        previous_equity = float(capital)
        snapshots, trades, periods, turnover_rows = [], [], [], []
        current_period = None
        for d_i, day in enumerate(sessions[sessions >= min(exec_schedule)]):
            prices = px.loc[day]
            for ticker in list(positions):
                p = prices.get(ticker, np.nan)
                if pd.notna(p) and p > 0 and last_px.get(ticker, 0) > 0:
                    positions[ticker] *= p / last_px[ticker]
                    last_px[ticker] = p
            short_value = sum(-v for v in positions.values() if v < 0)
            borrow = short_value * borrow_bps / 10000 / 252 if with_costs and d_i else 0.0
            cash -= borrow
            equity_before = cash + sum(positions.values())
            turnover = 0.0
            if day in exec_schedule:
                signal_date, weights = exec_schedule[day]
                prior_period = current_period
                if prior_period is not None:
                    prior_period["exit_date"] = day
                    periods.append(prior_period)
                trade_rows = []
                desired_names = set(positions) | set(weights.index)
                fillable = [ticker for ticker in desired_names
                            if pd.notna(prices.get(ticker, np.nan)) and prices.get(ticker, 0) > 0]
                scale = 1.0
                fee_rate = (commission_bps + slippage_bps) / 10000 if with_costs else 0.0
                # Reserve long-only transaction costs inside equity so cash does
                # not become negative from an otherwise fully-invested target.
                if mode == "Long-only" and fillable and all(float(v) >= 0 for v in weights):
                    def projected_cash(factor):
                        change = sum(factor * float(weights.get(t, 0.0)) * equity_before - positions.get(t, 0.0)
                                     for t in fillable)
                        fees = fee_rate * sum(abs(factor * float(weights.get(t, 0.0)) * equity_before - positions.get(t, 0.0))
                                              for t in fillable)
                        return cash - change - fees
                    if projected_cash(scale) < 0:
                        low, high = 0.0, 1.0
                        for _ in range(50):
                            mid = (low + high) / 2
                            if projected_cash(mid) >= 0: low = mid
                            else: high = mid
                        scale = low
                for ticker in sorted(desired_names):
                    p = prices.get(ticker, np.nan)
                    if pd.isna(p) or p <= 0:
                        continue
                    desired = float(weights.get(ticker, 0.0)) * equity_before * scale
                    old = positions.get(ticker, 0.0)
                    trade = desired - old
                    if abs(trade) < 1e-12:
                        continue
                    tv = tv21.loc[signal_date, ticker] if signal_date in tv21.index and ticker in tv21 else np.nan
                    participation = abs(trade) / tv if pd.notna(tv) and tv > 0 else np.nan
                    cost = abs(trade) * (commission_bps + slippage_bps) / 10000 if with_costs else 0.0
                    cash -= trade + cost
                    positions[ticker] = desired
                    last_px[ticker] = p
                    trade_rows.append({"date": day, "signal_date": signal_date, "ticker": ticker,
                                       "trade_value": trade, "cost": cost, "participation": participation})
                trades.extend(trade_rows)
                turnover = sum(abs(r["trade_value"]) for r in trade_rows) / max(abs(equity_before), 1e-12)
                current_period = {"signal_date": signal_date, "exec_date": day,
                                  "longs": [t for t, v in weights.items() if v > 0],
                                  "shorts": [t for t, v in weights.items() if v < 0], "turnover": turnover}
            long_value = sum(v for v in positions.values() if v > 0)
            short_value = sum(-v for v in positions.values() if v < 0)
            equity = cash + sum(positions.values())
            snapshots.append({"date": day, "equity": equity, "cash": cash,
                              "long_value": long_value, "short_value": short_value,
                              "gross": long_value + short_value,
                              "net": long_value - short_value,
                              "n_long": sum(v > 0 for v in positions.values()),
                              "n_short": sum(v < 0 for v in positions.values()),
                              "return": equity / previous_equity - 1 if previous_equity else 0.0,
                              "borrow_cost": borrow})
            turnover_rows.append({"date": day, "turnover": turnover})
            previous_equity = equity
        if current_period is not None:
            current_period["exit_date"] = sessions[-1]
            periods.append(current_period)
        df = pd.DataFrame(snapshots).set_index("date")
        return df, pd.DataFrame(trades), pd.DataFrame(periods), pd.DataFrame(turnover_rows).set_index("date")["turnover"]

    net_df, trades, periods, turnover = simulate(True)
    gross_df, _, _, _ = simulate(False)
    return {"returns": net_df["return"], "returns_gross": gross_df["return"],
            "equity": net_df["equity"],
            "equity_gross": gross_df["equity"], "exposure": net_df,
            "trades": trades, "periods": periods, "weights": pd.DataFrame(signals).T.fillna(0),
            "turnover": turnover, "mode": mode}


def vectorized_backtest(panel, weights, execution="Next-day open", capital=1_000_000):
    """Zero-cost price-matrix cross-check for the event-driven target weights."""
    price_col = "adj_close" if "close" in execution.lower() else "adj_open"
    px = panel[price_col].unstack("ticker").sort_index()
    signals = pd.DataFrame(weights).T.sort_index()
    sessions = px.index
    lag = _execution_lag(execution)
    events = {}
    for signal_date, row in signals.iterrows():
        if signal_date not in sessions or row.abs().sum() == 0:
            continue
        i = sessions.get_loc(signal_date) + lag
        if i < len(sessions): events[sessions[i]] = row.dropna()
    cash, values, held, last = float(capital), [], {}, {}
    for day in sessions[sessions >= min(events)] if events else []:
        prices = px.loc[day]
        for ticker in list(held):
            p, p0 = prices.get(ticker, np.nan), last.get(ticker, np.nan)
            if pd.notna(p) and pd.notna(p0) and p0 > 0:
                held[ticker] *= p / p0
                last[ticker] = p
        equity = cash + sum(held.values())
        if day in events:
            w = events[day]
            desired = {t: float(weight) * equity for t, weight in w.items() if pd.notna(prices.get(t, np.nan))}
            for ticker in set(held) | set(desired):
                p = prices.get(ticker, np.nan)
                if pd.isna(p) or p <= 0:
                    continue
                trade = desired.get(ticker, 0.0) - held.get(ticker, 0.0)
                cash -= trade
                if ticker in desired:
                    held[ticker] = desired[ticker]
                    last[ticker] = p
                else:
                    held.pop(ticker, None)
                    last.pop(ticker, None)
            equity = cash + sum(held.values())
        values.append((day, equity))
    return pd.Series(dict(values), name="equity", dtype=float)


def benchmarks(panel, preds, rebalance_every=5, execution="Next-day open", capital=1_000_000, nsei=None):
    dates = pd.DatetimeIndex(sorted(preds.index.get_level_values("date").unique()))
    liquid = panel[panel["liquid"]] if "liquid" in panel else panel
    weights = {}
    for signal_date in dates[::max(int(rebalance_every), 1)]:
        if signal_date not in liquid.index.get_level_values("date"):
            continue
        names = liquid.xs(signal_date, level="date").index.tolist()
        if names:
            weights[signal_date] = pd.Series(1 / len(names), index=names)
    ew_equity = vectorized_backtest(panel, weights, execution, capital)
    ew_returns = ew_equity.pct_change().fillna(0).rename("Equal-weight universe")
    nifty_returns = pd.Series(dtype=float) if nsei is None else pd.Series(nsei).dropna()
    if not nifty_returns.empty:
        nifty_returns = nifty_returns.reindex(ew_equity.index).fillna(0)
        nifty_returns.iloc[0] = 0.0
    return {"equal_weight": ew_returns,
            "equal_weight_equity": (1 + ew_returns).cumprod() * capital,
            "nifty": nifty_returns,
            "nifty_equity": (1 + nifty_returns).cumprod() * capital if len(nifty_returns) else pd.Series(dtype=float),
            "universe_size": liquid.groupby(level="date").size()}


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
            "Information ratio": active.mean() / active.std() * np.sqrt(252) if active is not None and active.std() else np.nan,
            "Annualized active return": active.mean() * 252 if active is not None else np.nan}


def drawdown_table(equity, top=5):
    e = pd.Series(equity).dropna()
    if e.empty:
        return pd.DataFrame(columns=["start", "trough", "recovery", "drawdown", "days"])
    dd = e / e.cummax() - 1
    below = dd < 0
    group = (below != below.shift(fill_value=False)).cumsum()
    rows = []
    for _, segment in dd[below].groupby(group[below]):
        start, trough = segment.index[0], segment.idxmin()
        endpos = e.index.get_loc(segment.index[-1])
        peak = e.loc[:start].max()
        rec = e.index[(e.index > segment.index[-1]) & (e >= peak)]
        rows.append({"start": start, "trough": trough, "recovery": rec[0] if len(rec) else pd.NaT,
                     "drawdown": segment.min(), "days": endpos - e.index.get_loc(start) + 1})
    return pd.DataFrame(rows).sort_values("drawdown").head(top).reset_index(drop=True) if rows else pd.DataFrame()


def subperiod_stats(returns, nsei_close, rf=0.0):
    r = pd.Series(returns).dropna()
    bench = pd.Series(nsei_close).dropna()
    if r.empty:
        return pd.DataFrame(), pd.DataFrame()
    def summarize(series):
        return perf_stats(series, rf)
    yearly = pd.DataFrame({str(year): summarize(group) for year, group in r.groupby(r.index.year)}).T
    vol = bench.pct_change().rolling(63, min_periods=42).std() * np.sqrt(252)
    percentile = vol.rank(pct=True) * 100
    aligned = r.to_frame("return").join(percentile.rename("vol_percentile"), how="inner")
    aligned["regime"] = pd.cut(aligned.vol_percentile, [0, 33.333, 66.667, 100.001],
                               labels=["Low volatility", "Medium volatility", "High volatility"], include_lowest=True)
    regimes = pd.DataFrame({str(regime): summarize(group["return"]) for regime, group in aligned.groupby("regime", observed=False)}).T
    return yearly, regimes


def deflated_sharpe(returns, n_trials, trial_sharpes=None, rf=0.0):
    from scipy.stats import kurtosis, norm, skew
    r = pd.Series(returns).dropna().astype(float) - rf / 252
    n = len(r)
    if n < 30:
        return {"dsr": np.nan, "sr_daily": np.nan, "sr0_annual": np.nan, "n_trials": n_trials,
                "n_days": n, "message": "Not enough daily observations for DSR (minimum 30)."}
    sr = r.mean() / r.std(ddof=1) if r.std(ddof=1) else 0.0
    g3 = skew(r, bias=False)
    g4 = kurtosis(r, fisher=False, bias=False)
    n_trials = max(int(n_trials), 1)
    if n_trials < 2:
        sr0 = 0.0
    else:
        sharpes = pd.Series(trial_sharpes, dtype=float).dropna() if trial_sharpes is not None else pd.Series(dtype=float)
        variance = sharpes.var(ddof=1) if len(sharpes) >= 2 else 1 / max(n - 1, 1)
        gamma = 0.5772156649
        z = (1 - gamma) * norm.ppf(1 - 1 / n_trials) + gamma * norm.ppf(1 - 1 / (n_trials * np.e))
        sr0 = np.sqrt(max(variance, 0)) * z
    denom = 1 - g3 * sr + (g4 - 1) / 4 * sr ** 2
    dsr = norm.cdf((sr - sr0) * np.sqrt(n - 1) / np.sqrt(denom)) if denom > 0 else np.nan
    return {"dsr": dsr, "sr_daily": sr, "sr0_annual": sr0 * np.sqrt(252),
            "n_trials": n_trials, "n_days": n, "skew": g3, "kurtosis": g4}
