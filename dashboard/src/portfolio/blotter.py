"""Build first-allocation long-only orders from target weights and closing prices."""

import numpy as np
import pandas as pd


_COLUMNS = [
    "ticker", "target_weight", "price_inr", "target_value_inr", "target_shares",
    "action", "status",
]


def build_order_blotter(
    target_weights: pd.Series,
    latest_prices: pd.Series,
    capital_inr: float = 500_000.0,
) -> pd.DataFrame:
    """Create opening buy orders assuming zero current holdings.

    Target weights must be non-negative. Whole-share target values equal the
    target weight times capital, rounded down to shares at the closing price.
    """
    if not np.isfinite(capital_inr) or capital_inr < 0:
        raise ValueError("capital_inr must be finite and non-negative")
    rows = []
    for ticker, raw_weight in target_weights.items():
        try:
            weight = float(raw_weight)
        except (TypeError, ValueError):
            weight = np.nan
        if np.isfinite(weight) and weight < 0:
            raise ValueError(f"Negative target weight for {ticker!r}; order plan is long-only")
        target_value = weight * capital_inr if np.isfinite(weight) else np.nan
        try:
            raw_price = float(latest_prices.get(ticker, np.nan))
        except (TypeError, ValueError):
            raw_price = np.nan
        valid_price = np.isfinite(raw_price) and raw_price > 0
        if not np.isfinite(weight):
            rows.append({"ticker": ticker, "target_weight": np.nan,
                         "price_inr": raw_price if np.isfinite(raw_price) else np.nan,
                         "target_value_inr": np.nan, "target_shares": pd.NA,
                         "action": "UNAVAILABLE", "status": "INVALID_WEIGHT"})
            continue
        if not valid_price:
            rows.append({"ticker": ticker, "target_weight": weight,
                         "price_inr": raw_price if np.isfinite(raw_price) else np.nan,
                         "target_value_inr": target_value, "target_shares": pd.NA,
                         "action": "UNAVAILABLE", "status": "INVALID_PRICE"})
            continue
        shares = int(np.trunc(target_value / raw_price))
        action = "BUY" if weight > 0 else "NO POSITION"
        rows.append({"ticker": ticker, "target_weight": weight,
                     "price_inr": raw_price, "target_value_inr": target_value,
                     "target_shares": shares,
                     "action": action, "status": "READY"})
    result = pd.DataFrame(rows, columns=_COLUMNS)
    if result.empty:
        return result
    result["target_shares"] = result["target_shares"].astype("Int64")
    return result.sort_values("target_value_inr", ascending=False, na_position="last").reset_index(drop=True)
