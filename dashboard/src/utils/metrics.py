"""Return and active-management diagnostics."""

import numpy as np
import pandas as pd


def compute_portfolio_metrics(
    returns: pd.Series, benchmark_returns: pd.Series | None = None, rf_annual: float = 0.06,
) -> dict:
    """Compute annualized return, volatility, Sharpe, IR, drawdown, and active-law IR."""
    names = ["ann_return", "ann_vol", "sharpe", "info_ratio", "max_drawdown", "fundamental_law_ir"]
    r = returns.replace([np.inf, -np.inf], np.nan).dropna().astype(float)
    if len(r) < 2:
        return {name: np.nan for name in names}
    ann_ret = float((1.0 + r).prod() ** (252.0 / len(r)) - 1.0) if (1.0 + r).prod() >= 0 else np.nan
    ann_vol = float(r.std(ddof=1) * np.sqrt(252.0))
    rf_daily = (1.0 + rf_annual) ** (1.0 / 252.0) - 1.0
    excess = r - rf_daily
    sharpe = float(excess.mean() / excess.std(ddof=1) * np.sqrt(252.0)) if excess.std(ddof=1) > 0 else np.nan
    info_ratio = np.nan
    if benchmark_returns is not None:
        b = benchmark_returns.replace([np.inf, -np.inf], np.nan).dropna()
        common = r.index.intersection(b.index)
        if len(common) > 2:
            active = r.loc[common] - b.loc[common]
            te = active.std(ddof=1) * np.sqrt(252.0)
            if te > 0:
                info_ratio = float(active.mean() * 252.0 / te)
    curve = (1.0 + r).cumprod()
    max_dd = float((curve / curve.cummax() - 1.0).min())
    return {"ann_return": ann_ret, "ann_vol": ann_vol, "sharpe": sharpe,
            "info_ratio": info_ratio, "max_drawdown": max_dd, "fundamental_law_ir": np.nan}


def fundamental_law_ir(ic: float, breadth: float) -> float:
    """Estimate active IR as IC times square root of independent breadth."""
    if not np.isfinite(ic) or not np.isfinite(breadth) or breadth < 0:
        return np.nan
    return float(ic * np.sqrt(breadth))
