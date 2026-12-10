"""Focused checks for selected signals, portfolio sizing, and order semantics."""

import numpy as np
import pandas as pd
import pytest

from src.ingestion import fundamentals
from src.portfolio import backtest
from src.portfolio.blotter import build_order_blotter
from src.portfolio.optimizers import optimize_weights
from src.portfolio.selection import get_factor_signal, select_top_tickers


def test_selected_factor_signal_drives_backtest_top_k(monkeypatch):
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

    def fake_optimizer(returns_df, method):
        optimizer_calls.append((list(returns_df.columns), method))
        return pd.Series(1.0 / len(returns_df.columns), index=returns_df.columns)

    monkeypatch.setattr(backtest, "optimize_weights", fake_optimizer)
    result = backtest.run_walk_forward_backtest(
        prices, selected_signal, method="equal_weight", lookback_days=2,
        rebalance_days=3, top_k=2,
    )

    assert not result.empty
    assert optimizer_calls[0] == (["C", "D"], "equal_weight")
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

    assert rows.loc["AAA", "target_value_inr"] == 60_000
    assert rows.loc["AAA", "target_shares"] == 300
    assert rows.loc["AAA", "action"] == "BUY"
    assert rows.loc["BBB", "target_value_inr"] == 40_000
    assert rows.loc["BBB", "target_shares"] == 400
    assert rows["status"].eq("READY").all()


def test_order_plan_rejects_negative_weights():
    weights = pd.Series({"LONG.NS": 0.8, "INVALID.NS": -0.2})
    prices = pd.Series({"LONG.NS": 1_000.0, "INVALID.NS": 1_000.0})

    with pytest.raises(ValueError, match="Negative target weight.*long-only"):
        build_order_blotter(weights, prices, capital_inr=100_000)


def test_invalid_prices_remain_visible_in_order_plan():
    weights = pd.Series({"MISSING.NS": 0.5, "ZERO.NS": 0.5})
    prices = pd.Series({"ZERO.NS": 0.0})
    blotter = build_order_blotter(weights, prices, capital_inr=100_000).set_index("ticker")

    assert set(blotter.index) == {"MISSING.NS", "ZERO.NS"}
    assert blotter["status"].eq("INVALID_PRICE").all()
    assert blotter["action"].eq("UNAVAILABLE").all()
    assert blotter["target_shares"].isna().all()
    assert blotter["target_value_inr"].eq(50_000).all()


def test_every_optimizer_returns_nonnegative_weights_summing_to_one():
    rng = np.random.default_rng(51)
    returns = pd.DataFrame(rng.normal(0.0005, 0.02, size=(80, 5)),
                           columns=["A", "B", "C", "D", "E"])
    for method in ["equal_weight", "min_vol", "max_sharpe", "kelly_half", "risk_parity", "hrp"]:
        weights = optimize_weights(returns, method=method)
        assert np.isfinite(weights.to_numpy()).all()
        assert (weights >= 0).all()
        assert np.isclose(weights.sum(), 1.0, atol=1e-4)


def test_optimizer_returns_empty_for_no_usable_return_columns():
    returns = pd.DataFrame({"A": [np.nan, np.nan], "B": [np.inf, -np.inf]})
    for method in ["equal_weight", "min_vol", "max_sharpe", "kelly_half", "risk_parity", "hrp"]:
        assert optimize_weights(returns, method=method).empty


def test_backtest_holds_only_long_positions_and_charges_turnover_costs(monkeypatch):
    dates = pd.date_range("2024-01-01", periods=6, freq="B")
    close = pd.DataFrame({
        "A": [100.0, 100.0, 110.0, 121.0, 121.0, 121.0],
        "B": [100.0, 100.0, 100.0, 100.0, 110.0, 110.0],
    }, index=dates)
    prices = close.stack().rename("close").to_frame()
    prices.index.names = ["date", "ticker"]
    signal = pd.Series(
        [2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0],
        index=pd.MultiIndex.from_product([dates, ["A", "B"]], names=["date", "ticker"]),
    )
    optimizer_calls = []

    def fake_optimizer(returns_df, method):
        optimizer_calls.append(list(returns_df.columns))
        return pd.Series(1.0, index=returns_df.columns)

    monkeypatch.setattr(backtest, "optimize_weights", fake_optimizer)
    strategy = backtest.run_walk_forward_backtest(
        prices, signal, method="equal_weight", lookback_days=2,
        rebalance_days=2, top_k=1, cost_bps=100,
    )

    # First rebalance pays 1% entry cost; the A-to-B switch trades 200% turnover.
    np.testing.assert_allclose(strategy.to_numpy(), [0.09, 0.10, 0.08, 0.0])
    assert optimizer_calls == [["A"], ["B"]]
    assert (strategy > -1.0).all()


def test_backtest_rejects_negative_optimizer_weights(monkeypatch):
    dates = pd.date_range("2024-01-01", periods=4, freq="B")
    close = pd.DataFrame({"A": [100.0, 101.0, 102.0, 103.0]}, index=dates)
    prices = close.stack().rename("close").to_frame()
    prices.index.names = ["date", "ticker"]
    signal = pd.Series(1.0, index=prices.index)
    monkeypatch.setattr(backtest, "optimize_weights", lambda returns, method: pd.Series({"A": -1.0}))

    with pytest.raises(ValueError, match="backtests require long-only allocations"):
        backtest.run_walk_forward_backtest(prices, signal, lookback_days=2)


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
