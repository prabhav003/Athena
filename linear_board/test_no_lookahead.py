"""Synthetic causal checks; these tests never access the network."""
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal, assert_series_equal

import core


def synthetic_prices(n_dates=780, n_tickers=6, seed=17):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-04", periods=n_dates)
    raw = {}
    industries = {}
    for j in range(n_tickers):
        ticker = f"T{j}.NS"
        returns = rng.normal(0.0003, 0.015, n_dates)
        close = 100 * np.cumprod(1 + returns)
        raw[ticker] = pd.DataFrame({"Open": close * (1 + rng.normal(0, .002, n_dates)),
                                    "High": close * 1.01, "Low": close * .99,
                                    "Close": close, "Adj Close": close,
                                    "Volume": rng.integers(10000, 100000, n_dates)}, index=dates)
        industries[ticker] = f"industry_{j % 3}"
    return raw, pd.Series(industries)


def test_features_and_liquidity_do_not_use_future_rows():
    raw, industries = synthetic_prices()
    panel, features, _ = core.build_panel(raw, industries)
    panel = core.add_liquid(panel, 5)
    date = panel.index.get_level_values("date").unique()[600]
    changed = {ticker: frame.copy() for ticker, frame in raw.items()}
    for frame in changed.values():
        future = frame.index > date
        frame.loc[future, ["Open", "High", "Low", "Close", "Adj Close"]] *= 3
        frame.loc[future, "Volume"] *= 4
    altered, _, _ = core.build_panel(changed, industries)
    altered = core.add_liquid(altered, 5)
    idx = (date, "T0.NS")
    assert_series_equal(panel.loc[idx, features], altered.loc[idx, features], check_names=False)
    assert panel.loc[idx, "liq_rank"] == altered.loc[idx, "liq_rank"]
    future_close = raw["T0.NS"]["Adj Close"].iloc[raw["T0.NS"].index.get_loc(date) + 5]
    current_close = raw["T0.NS"].loc[date, "Adj Close"]
    assert np.isclose(panel.loc[idx, "fwd_5d"], future_close / current_close - 1)


def test_walk_forward_embargo_and_predictions_are_out_of_sample():
    raw, industries = synthetic_prices(n_dates=900)
    panel, features, _ = core.build_panel(raw, industries)
    panel = core.add_liquid(panel, 6)
    result = core.walk_forward(panel, features, "Ridge", h=5, min_train_days=504,
                               retrain_every=21, ridge_alpha=10)
    retrains = result["retrains"]
    dates = pd.DatetimeIndex(panel.index.get_level_values("date").unique()).sort_values()
    for row in retrains.itertuples(index=False):
        assert row.train_end < row.model_date
        assert dates.get_loc(row.model_date) - dates.get_loc(row.train_end) >= 5
    assert not result["preds"].empty
    assert result["preds"].index.get_level_values("date").min() >= retrains.model_date.min()


def test_predictions_do_not_change_when_future_prices_are_modified():
    raw, industries = synthetic_prices(n_dates=780)
    panel, features, _ = core.build_panel(raw, industries)
    panel = core.add_liquid(panel, 6)
    eligible_dates = panel.index.get_level_values("date").unique().sort_values()
    cutoff = eligible_dates[int(len(eligible_dates) * 0.75)]
    changed = {ticker: frame.copy() for ticker, frame in raw.items()}
    for frame in changed.values():
        future = frame.index > cutoff
        frame.loc[future, ["Open", "High", "Low", "Close", "Adj Close"]] *= 2.5
        frame.loc[future, "Volume"] *= 3
    altered, _, _ = core.build_panel(changed, industries)
    altered = core.add_liquid(altered, 6)
    original_result = core.walk_forward(panel, features, "Ridge", h=5,
        min_train_days=250, retrain_every=21, ridge_alpha=10)
    changed_result = core.walk_forward(altered, features, "Ridge", h=5,
        min_train_days=250, retrain_every=21, ridge_alpha=10)
    original = original_result["preds"].loc[pd.IndexSlice[:cutoff, :], ["pred", "model_date"]]
    modified = changed_result["preds"].loc[pd.IndexSlice[:cutoff, :], ["pred", "model_date"]]
    assert_frame_equal(original, modified, check_exact=False, rtol=1e-10, atol=1e-12)


def test_backtest_next_day_execution_does_not_enter_on_signal_date():
    raw, industries = synthetic_prices(n_dates=620, n_tickers=6)
    panel, features, _ = core.build_panel(raw, industries)
    panel = core.add_liquid(panel, 6)
    dates = panel.index.get_level_values("date").unique().sort_values()[500:]
    rows = []
    for date in dates:
        for ticker in raw:
            rows.append({"date": date, "ticker": ticker, "pred": float(int(ticker[1])), "actual": 0.01, "model_date": date})
    preds = pd.DataFrame(rows).set_index(["date", "ticker"]).sort_index()
    result = core.backtest(panel, preds, h=5, k=2, min_positions=2,
                           sign_filter=False, rebalance_every=5,
                           commission_bps=0, slippage_bps=0,
                           execution="Next-day open")
    assert not result["periods"].empty
    assert (result["periods"].exec_date > result["periods"].signal_date).all()
    assert np.allclose(result["exposure"]["equity"],
                       result["exposure"]["cash"] + result["exposure"]["long_value"] - result["exposure"]["short_value"])
    assert (result["exposure"]["cash"] >= -1e-6 * result["exposure"]["equity"]).all()
    weights = core.target_weights(preds, k=2, min_positions=2, sign_filter=False, rebalance_every=5)
    vectorized = core.vectorized_backtest(panel, weights, "Next-day open")
    aligned = result["equity_gross"].to_frame("event").join(vectorized.rename("vectorized"), how="inner")
    assert (aligned.event - aligned.vectorized).abs().max() < 1e-8
    with_costs = core.backtest(panel, preds, h=5, k=2, min_positions=2,
                               sign_filter=False, rebalance_every=5,
                               commission_bps=10, slippage_bps=5,
                               execution="Next-day open")
    assert (with_costs["exposure"]["cash"] >= -1e-6 * with_costs["exposure"]["equity"]).all()


def test_long_short_event_ledger_and_costs():
    raw, industries = synthetic_prices(n_dates=620, n_tickers=6)
    panel, _, _ = core.build_panel(raw, industries)
    panel = core.add_liquid(panel, 6)
    dates = panel.index.get_level_values("date").unique().sort_values()[500:]
    rows = []
    for date in dates:
        for i, ticker in enumerate(raw):
            rows.append({"date": date, "ticker": ticker, "pred": float(i - 2.5),
                         "actual": 0.01, "fwd_ret": 0.01, "model_date": date})
    preds = pd.DataFrame(rows).set_index(["date", "ticker"]).sort_index()
    result = core.backtest(panel, preds, mode="Long-short", k=2, min_positions=2,
                           sign_filter=True, rebalance_every=5,
                           commission_bps=10, slippage_bps=5, borrow_bps=100,
                           execution="Next-day open")
    assert (result["exposure"]["n_long"] > 0).any()
    assert (result["exposure"]["n_short"] > 0).any()
    assert (result["trades"]["cost"] >= 0).all()
    assert np.allclose(result["exposure"]["equity"],
                       result["exposure"]["cash"] + result["exposure"]["long_value"] - result["exposure"]["short_value"])


def test_autotuned_regularized_models_refit_selected_alpha():
    raw, industries = synthetic_prices(n_dates=780)
    panel, features, _ = core.build_panel(raw, industries)
    panel = core.add_liquid(panel, 6)
    for model in ["Ridge", "Lasso"]:
        result = core.walk_forward(panel, features, model, h=5, min_train_days=300,
                                   retrain_every=63, autotune=True, rank_features=True)
        assert not result["coefs"].empty
        assert result["coefs"].notna().any().any()
        assert not result["preds"].empty


def test_deflated_sharpe_single_trial_uses_zero_benchmark():
    rng = np.random.default_rng(4)
    returns = pd.Series(rng.normal(0.0004, 0.01, 300))
    result = core.deflated_sharpe(returns, n_trials=1)
    assert result["sr0_annual"] == 0
    assert 0 <= result["dsr"] <= 1
