"""Forward-return factor diagnostics: IC, quantile spreads, and turnover."""

import numpy as np
import pandas as pd
from scipy import stats


def evaluate_factor_signal(
    prices_df: pd.DataFrame, factor_series: pd.Series,
    horizons: tuple[int, ...] = (5, 10, 21, 42), n_quantiles: int = 5,
) -> dict:
    """Summarize cross-sectional Spearman IC and forward-return quantile outcomes."""
    if n_quantiles < 2 or any(h <= 0 for h in horizons):
        raise ValueError("n_quantiles must be >= 2 and horizons must be positive")
    if prices_df.empty:
        return {"detail": pd.DataFrame(), "ic_series": pd.DataFrame(), "summary": pd.DataFrame()}
    close = prices_df["close"].unstack("ticker").sort_index()
    f_wide = factor_series.unstack("ticker").reindex(index=close.index, columns=close.columns)
    fwd = {h: close.shift(-h) / close - 1.0 for h in horizons}
    records, ic_rows = [], []
    previous_top: dict[int, set] = {}
    for dt in close.index:
        sig = f_wide.loc[dt].dropna()
        if len(sig) < n_quantiles * 2:
            continue
        quantile = pd.Series(pd.qcut(sig.rank(method="first"), q=n_quantiles, labels=False) + 1, index=sig.index)
        entry = {"date": dt}
        for h, returns in fwd.items():
            common = sig.index.intersection(returns.loc[dt].dropna().index)
            if len(common) < n_quantiles * 2:
                continue
            ranks, realized = sig.loc[common], returns.loc[dt, common]
            groups = quantile.loc[common]
            ic, _ = stats.spearmanr(ranks, realized)
            entry[f"{h}D"] = float(ic) if np.isfinite(ic) else np.nan
            top = set(groups.index[groups == n_quantiles])
            old = previous_top.get(h)
            turnover = np.nan if old is None else 1.0 - len(top & old) / max(len(top), 1)
            previous_top[h] = top
            for q, mean_ret in realized.groupby(groups).mean().items():
                records.append({"date": dt, "horizon": f"{h}D", "quantile": int(q),
                                "fwd_return": float(mean_ret),
                                "top_turnover": float(turnover) if int(q) == n_quantiles else np.nan})
        ic_rows.append(entry)
    detail = pd.DataFrame(records, columns=["date", "horizon", "quantile", "fwd_return", "top_turnover"])
    ic = pd.DataFrame(ic_rows).set_index("date") if ic_rows else pd.DataFrame(index=pd.DatetimeIndex([], name="date"))
    summary = []
    for h in horizons:
        key = f"{h}D"
        values = ic[key].dropna() if key in ic else pd.Series(dtype=float)
        if len(values) > 2:
            t_stat, p_value = stats.ttest_1samp(values, 0.0, nan_policy="omit")
            mean, std = float(values.mean()), float(values.std(ddof=1))
            ir = mean / std if std > 0 else np.nan
        else:
            mean = std = ir = t_stat = p_value = np.nan
        part = detail.loc[detail.horizon == key] if not detail.empty else detail
        q_mean = part.groupby("quantile").fwd_return.mean() if not part.empty else pd.Series(dtype=float)
        summary.append({"horizon": key, "ic_mean": mean, "ic_std": std, "risk_adj_ic": ir,
                        "t_stat": float(t_stat) if np.isfinite(t_stat) else np.nan,
                        "p_value": float(p_value) if np.isfinite(p_value) else np.nan,
                        "q_top_minus_bottom": float(q_mean.get(n_quantiles, np.nan) - q_mean.get(1, np.nan)),
                        "top_quantile_turnover": float(part.top_turnover.mean()) if not part.empty else np.nan})
    return {"detail": detail, "ic_series": ic.sort_index(), "summary": pd.DataFrame(summary)}
