"""Cross-sectional momentum, value, volatility/liquidity, and quality factors."""

import numpy as np
import pandas as pd


def winsorize_cross_section(s: pd.Series, lower_q: float = 0.01, upper_q: float = 0.99) -> pd.Series:
    """Clip a cross-section, preserving missing values and handling empty input."""
    valid = s.dropna()
    if valid.empty:
        return s
    return s.clip(lower=valid.quantile(lower_q), upper=valid.quantile(upper_q))


def engineer_alpha_factors(prices_df: pd.DataFrame, fund_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Compute point-in-time factor panels and within-date standardized signals."""
    if prices_df.empty:
        return pd.DataFrame(index=pd.MultiIndex.from_arrays([[], []], names=["date", "ticker"]))
    close = prices_df["close"].unstack("ticker").sort_index()
    volume = prices_df["volume"].unstack("ticker").reindex_like(close)
    daily_ret = close.pct_change(fill_method=None)
    vol_21d = daily_ret.rolling(21, min_periods=10).std()
    panel = {
        "mom_1m": close.pct_change(21, fill_method=None),
        "mom_3m": close.pct_change(63, fill_method=None),
        "mom_12m_vol_adj": close.pct_change(252, fill_method=None) / vol_21d.replace(0, np.nan),
        "low_vol_21d": -vol_21d,
        "short_rev_5d": -close.pct_change(5, fill_method=None),
        "dollar_vol_20d": (close * volume).rolling(20, min_periods=10).mean(),
    }
    factors = pd.concat({name: frame.stack(future_stack=True) for name, frame in panel.items()}, axis=1)
    if fund_df is not None and not fund_df.empty:
        if not isinstance(fund_df.index, pd.MultiIndex) or fund_df.index.nlevels != 2:
            raise ValueError("fund_df must be indexed by (date, ticker)")
        aligned = fund_df.reindex(factors.index)
        if "pe_trailing" in aligned:
            factors["earnings_yield_proxy"] = 1.0 / aligned["pe_trailing"].where(aligned["pe_trailing"] > 0)
        if "pb_ratio" in aligned:
            factors["book_to_price_proxy"] = 1.0 / aligned["pb_ratio"].where(aligned["pb_ratio"] > 0)
        if "roe" in aligned:
            factors["roe"] = aligned["roe"]
        if "debt_to_equity" in aligned:
            factors["low_leverage"] = -aligned["debt_to_equity"]

    factors = factors.sort_index()
    signal_cols = [c for c in factors.columns if c != "dollar_vol_20d"]
    for col in signal_cols:
        clipped = factors[col].groupby(level="date", sort=False).transform(winsorize_cross_section)
        groups = clipped.groupby(level="date", sort=False)
        std = groups.transform("std").replace(0, np.nan)
        factors[f"{col}_z"] = (clipped - groups.transform("mean")) / std
    z_cols = [f"{c}_z" for c in signal_cols]
    factors["composite_alpha"] = factors[z_cols].mean(axis=1) if z_cols else np.nan
    return factors

