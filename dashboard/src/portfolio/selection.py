"""Shared alpha-signal lookup and top-K stock selection."""

import pandas as pd


def get_factor_signal(factors: pd.DataFrame, factor_name: str | None) -> pd.Series | None:
    """Return the selected signal, or None when no signal is selected/available."""
    if factor_name is None:
        return None
    if factor_name not in factors.columns:
        raise KeyError(f"Unknown factor signal: {factor_name}")
    return factors[factor_name]


def select_top_tickers(signal_values: pd.Series, top_k: int) -> list[str]:
    """Select up to top_k tickers by descending signal, ignoring missing scores."""
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    scores = signal_values.dropna()
    return list(scores.sort_values(ascending=False, kind="mergesort").head(top_k).index)
