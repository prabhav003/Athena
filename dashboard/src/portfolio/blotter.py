"""Convert target weights into INR share orders against current holdings."""

import numpy as np
import pandas as pd


def build_order_blotter(
    target_weights: pd.Series, latest_prices: pd.Series, capital_inr: float = 500_000.0,
    current_shares: pd.Series | None = None,
) -> pd.DataFrame:
    """Create target/current position and estimated trade value rows."""
    columns = ["ticker", "weight", "ltp_inr", "target_value_inr", "current_value_inr",
               "target_shares", "current_shares", "delta_shares", "est_trade_inr", "action"]
    if not np.isfinite(capital_inr) or capital_inr < 0:
        raise ValueError("capital_inr must be finite and non-negative")
    current = current_shares.reindex(target_weights.index).fillna(0.0) if current_shares is not None else pd.Series(0.0, index=target_weights.index)
    rows = []
    for ticker, weight in target_weights.items():
        price = float(latest_prices.get(ticker, np.nan))
        if not np.isfinite(price) or price <= 0 or not np.isfinite(weight):
            continue
        target_value = float(weight) * capital_inr
        target_shares = int(np.trunc(target_value / price))
        held_shares = int(current.get(ticker, 0))
        delta = target_shares - held_shares
        rows.append({"ticker": ticker, "weight": float(weight), "ltp_inr": price,
                     "target_value_inr": target_value, "current_value_inr": held_shares * price,
                     "target_shares": target_shares, "current_shares": held_shares,
                     "delta_shares": delta, "est_trade_inr": abs(delta) * price,
                     "action": "BUY" if delta > 0 else "SELL" if delta < 0 else "HOLD"})
    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(rows, columns=columns).sort_values("est_trade_inr", ascending=False).reset_index(drop=True)
