"""Focused checks for selected signals, portfolio sizing, and order semantics."""

import numpy as np
import pandas as pd

from src.ingestion import fundamentals
from src.portfolio import backtest
from src.portfolio.blotter import build_order_blotter
from src.portfolio.optimizers import optimize_weights
from src.portfolio.selection import get_factor_signal, select_top_tickers


def test_selected_factor_signal_drives_backtest_top_k_and_short_setting(monkeypatch):
    dates = pd.date_range("2024-01-01", periods=8, freq="B")
    tickers = ["A", "B", "C", "D"]
    close = pd.DataFrame(
        {ticker: np.arange(100.0, 108.0) + offset for ticker, offset in zip(tickers, [0, 4, 8, 12])},
        index=dates,
    )
    prices = close.stack().rename("close").to_frame()
    prices.index.names = ["date", "ticker"]
    factors = pd.DataFrame(
        {
            "momentum_z": [4, 3, 2, 1] * len(dates),
            "reversal_z": [1, 2, 4, 3] * len(dates),
        },
        index=pd.MultiIndex.from_product([dates, tickers], names=["date", "ticker"]),
    )
    selected_signal = get_factor_signal(factors, "reversal_z")
    assert selected_signal is not None
    assert select_top_tickers(selected_signal.xs(dates[1], level="date"), top_k=2) == ["C", "D"]

    optimizer_calls = []

    def fake_optimizer(returns_df, method, allow_short):
        optimizer_calls.append((list(returns_df.columns), allow_short))
        return pd.Series(1.0 / len(returns_df.columns), index=returns_df.columns)

    monkeypatch.setattr(backtest, "optimize_weights", fake_optimizer)
    result = backtest.run_walk_forward_backtest(
        prices, selected_signal, method="equal_weight", lookback_days=2,
        rebalance_days=3, top_k=2, allow_short=True,
    )

    assert not result.empty
    assert optimizer_calls[0] == (["C", "D"], True)
    assert all(len(names) <= 2 for names, _ in optimizer_calls)


def test_shared_top_k_selection_is_bounded_and_deterministic():
    scores = pd.Series({"A": 1.0, "B": np.nan, "C": 3.0, "D": 2.0})
    assert select_top_tickers(scores, top_k=2) == ["C", "D"]
    assert select_top_tickers(scores, top_k=20) == ["C", "D", "A"]


def test_long_only_orders_use_capital_as_target_value():
    weights = pd.Series({"AAA": 0.6, "BBB": 0.4})
    prices = pd.Series({"AAA": 200.0, "BBB": 100.0})
    blotter = build_order_blotter(weights, prices, capital_inr=100_000)
    rows = blotter.set_index("ticker")

    assert rows.loc["AAA", "signed_target_value_inr"] == 60_000
    assert rows.loc["AAA", "target_shares"] == 300
    assert rows.loc["AAA", "action"] == "BUY"
    assert rows.loc["BBB", "signed_target_value_inr"] == 40_000
    assert rows.loc["BBB", "target_shares"] == 400
    assert set(rows["side"]) == {"LONG"}
    assert rows["status"].eq("READY").all()


def test_long_short_orders_are_signed_and_gross_exposure_is_explicit():
    # Net weights sum to 1: ₹120,000 long less ₹20,000 short = ₹100,000 equity.
    weights = pd.Series({"LONG.NS": 1.2, "SHORT.NS": -0.2})
    prices = pd.Series({"LONG.NS": 1_000.0, "SHORT.NS": 1_000.0})
    blotter = build_order_blotter(weights, prices, capital_inr=100_000).set_index("ticker")

    assert np.isclose(weights.sum(), 1.0)
    assert np.isclose(blotter["signed_target_value_inr"].sum(), 100_000)
    assert np.isclose(blotter["target_exposure_inr"].sum(), 140_000)
    assert blotter.loc["LONG.NS", "target_shares"] == 120
    assert blotter.loc["LONG.NS", "action"] == "BUY"
    assert blotter.loc["SHORT.NS", "signed_target_value_inr"] == -20_000
    assert blotter.loc["SHORT.NS", "target_shares"] == -20
    assert blotter.loc["SHORT.NS", "side"] == "SHORT"
    assert blotter.loc["SHORT.NS", "action"] == "OPEN SHORT"


def test_invalid_prices_remain_visible_in_order_plan():
    weights = pd.Series({"MISSING.NS": 0.5, "ZERO.NS": 0.5})
    prices = pd.Series({"ZERO.NS": 0.0})
    blotter = build_order_blotter(weights, prices, capital_inr=100_000).set_index("ticker")

    assert set(blotter.index) == {"MISSING.NS", "ZERO.NS"}
    assert blotter["status"].eq("INVALID_PRICE").all()
    assert blotter["action"].eq("UNAVAILABLE").all()
    assert blotter["target_shares"].isna().all()
    assert blotter["signed_target_value_inr"].eq(50_000).all()


def test_all_short_enabled_optimizers_share_net_capital_convention():
    rng = np.random.default_rng(51)
    returns = pd.DataFrame(rng.normal(0.0005, 0.02, size=(80, 5)),
                           columns=["A", "B", "C", "D", "E"])
    for method in ["equal_weight", "min_vol", "max_sharpe", "kelly_half", "risk_parity", "hrp"]:
        weights = optimize_weights(returns, method=method, allow_short=True)
        assert np.isfinite(weights.to_numpy()).all()
        assert np.isclose(weights.sum(), 1.0, atol=1e-4)
        assert np.abs(weights).sum() <= 1.5 + 1e-4


def test_fundamentals_are_returned_as_a_single_current_snapshot(monkeypatch):
    class FakeTicker:
        def __init__(self, ticker):
            self.info = {"trailingPE": 12.0, "priceToBook": 2.0, "returnOnEquity": 0.1,
                         "debtToEquity": 30.0}

    monkeypatch.setattr(fundamentals.yf, "Ticker", FakeTicker)
    snapshot = fundamentals.fetch_current_fundamental_snapshot(["AAA.NS", "BBB.NS"])

    assert snapshot.index.names == ["snapshot_date", "ticker"]
    assert snapshot.index.get_level_values("snapshot_date").nunique() == 1
    assert set(snapshot.index.get_level_values("ticker")) == {"AAA.NS", "BBB.NS"}
    assert snapshot["snapshot_type"].eq("current_yahoo_snapshot").all()
