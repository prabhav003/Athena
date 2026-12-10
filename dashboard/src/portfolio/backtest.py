"""Signal-driven walk-forward simulation with one-way turnover costs."""

import numpy as np
import pandas as pd

from src.portfolio.optimizers import optimize_weights
from src.portfolio.selection import select_top_tickers


def run_walk_forward_backtest(
    prices_df: pd.DataFrame, factor_series: pd.Series, method: str = "risk_parity",
    lookback_days: int = 126, rebalance_days: int = 21, top_k: int = 15,
    cost_bps: float = 10.0,
) -> pd.Series:
    """Use prior close signals and long-only weights; charge turnover costs at rebalance."""
    if lookback_days < 2 or rebalance_days < 1 or top_k < 1 or cost_bps < 0:
        raise ValueError("lookback_days >= 2, rebalance_days/top_k >= 1, and cost_bps >= 0 required")
    if prices_df.empty:
        return pd.Series(dtype=float, name="strategy_return")
    close = prices_df["close"].unstack("ticker").sort_index()
    returns = close.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    signal = factor_series.unstack("ticker").reindex(index=close.index, columns=close.columns)
    if len(close) <= lookback_days:
        return pd.Series(dtype=float, name="strategy_return")
    result = pd.Series(0.0, index=close.index[lookback_days:], name="strategy_return")
    current = pd.Series(0.0, index=close.columns)
    cost_rate = cost_bps / 10000.0
    for i in range(lookback_days, len(close)):
        date = close.index[i]
        if (i - lookback_days) % rebalance_days == 0:
            signal_date = close.index[i - 1]
            selected = select_top_tickers(signal.loc[signal_date], top_k)
            if selected:
                window = returns.iloc[i - lookback_days:i].reindex(columns=selected)
                target = optimize_weights(window, method=method)
                target_values = target.to_numpy(dtype=float)
                if not np.isfinite(target_values).all() or (target_values < -1e-10).any():
                    raise ValueError("optimizer returned invalid weights; backtests require long-only allocations")
                target = target.clip(lower=0.0)
                total_weight = float(target.sum())
                if not target.empty:
                    if total_weight <= 1e-12:
                        raise ValueError("optimizer returned zero total allocation for a non-empty portfolio")
                    target = target / total_weight
                updated = pd.Series(0.0, index=close.columns)
                updated.loc[target.index] = target
            else:
                updated = pd.Series(0.0, index=close.columns)
            result.loc[date] -= float((updated - current).abs().sum()) * cost_rate
            current = updated
        result.loc[date] += float((current * returns.loc[date].reindex(current.index).fillna(0.0)).sum())
    return result
