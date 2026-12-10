"""Smoke checks for point-in-time factors and normalized portfolio weights."""

import numpy as np
import pandas as pd

from src.factors.engineering import engineer_alpha_factors
from src.portfolio.optimizers import optimize_weights


def _sample_prices() -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    dates = pd.date_range("2023-01-01", periods=280, freq="B")
    tickers = ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS"]
    rng = np.random.default_rng(42)
    rows = []
    for ticker in tickers:
        close = 100 * np.cumprod(1 + rng.normal(0.0005, 0.015, len(dates)))
        rows.extend({"date": date, "ticker": ticker, "open": px, "high": px * 1.01,
                     "low": px * 0.99, "close": px, "volume": 1_000_000}
                    for date, px in zip(dates, close))
    frame = pd.DataFrame(rows).set_index(["date", "ticker"]).sort_index()
    return frame, dates


def test_factor_no_future_leakage_and_finite_weights():
    prices, dates = _sample_prices()
    cut = dates[200]
    truncated = prices.loc[prices.index.get_level_values("date") <= cut]
    full_factor = engineer_alpha_factors(prices).xs(cut, level="date")["mom_1m_z"]
    truncated_factor = engineer_alpha_factors(truncated).xs(cut, level="date")["mom_1m_z"]
    pd.testing.assert_series_equal(full_factor, truncated_factor)
    returns = truncated.close.unstack("ticker").pct_change(fill_method=None).dropna().tail(60)
    for method in ["equal_weight", "min_vol", "max_sharpe", "kelly_half", "risk_parity", "hrp"]:
        weights = optimize_weights(returns, method=method, allow_short=False)
        assert np.all(np.isfinite(weights.to_numpy()))
        assert np.isclose(weights.sum(), 1.0, atol=1e-4)


def test_slsqp_short_portfolios_remain_finite():
    prices, _ = _sample_prices()
    returns = prices.close.unstack("ticker").pct_change(fill_method=None).dropna().tail(60)
    for method in ["min_vol", "max_sharpe"]:
        weights = optimize_weights(returns, method=method, allow_short=True)
        assert np.all(np.isfinite(weights.to_numpy()))
        assert np.isclose(weights.sum(), 1.0, atol=1e-4)
        assert np.abs(weights).sum() <= 1.5 + 1e-4
