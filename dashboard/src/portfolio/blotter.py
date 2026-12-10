"""Build first-allocation orders from signed target weights and closing prices."""

import numpy as np
import pandas as pd


_COLUMNS = [
    "ticker", "side", "target_weight", "price_inr", "signed_target_value_inr",
    "target_exposure_inr", "target_shares", "action", "status",
]


def build_order_blotter(
    target_weights: pd.Series,
    latest_prices: pd.Series,
    capital_inr: float = 500_000.0,
) -> pd.DataFrame:
    """Create opening orders assuming zero current holdings.

    Portfolio capital is net equity. Signed target values equal weight times
    capital, so they sum to net capital when weights sum to one. Negative
    weights are short exposures; target_exposure_inr shows their absolute size.
    Whole share counts preserve the sign of the target weight.
    """
    if not np.isfinite(capital_inr) or capital_inr < 0:
        raise ValueError("capital_inr must be finite and non-negative")
    rows = []
    for ticker, raw_weight in target_weights.items():
        try:
            weight = float(raw_weight)
        except (TypeError, ValueError):
            weight = np.nan
        signed_value = weight * capital_inr if np.isfinite(weight) else np.nan
        side = "LONG" if weight > 0 else "SHORT" if weight < 0 else "FLAT"
        try:
            raw_price = float(latest_prices.get(ticker, np.nan))
        except (TypeError, ValueError):
            raw_price = np.nan
        valid_price = np.isfinite(raw_price) and raw_price > 0
        if not np.isfinite(weight):
            rows.append({"ticker": ticker, "side": "UNKNOWN", "target_weight": np.nan,
                         "price_inr": raw_price if np.isfinite(raw_price) else np.nan,
                         "signed_target_value_inr": np.nan, "target_exposure_inr": np.nan,
                         "target_shares": pd.NA, "action": "UNAVAILABLE", "status": "INVALID_WEIGHT"})
            continue
        if not valid_price:
            rows.append({"ticker": ticker, "side": side, "target_weight": weight,
                         "price_inr": raw_price if np.isfinite(raw_price) else np.nan,
                         "signed_target_value_inr": signed_value,
                         "target_exposure_inr": abs(signed_value), "target_shares": pd.NA,
                         "action": "UNAVAILABLE", "status": "INVALID_PRICE"})
            continue
        shares = int(np.trunc(signed_value / raw_price))
        action = "BUY" if weight > 0 else "OPEN SHORT" if weight < 0 else "NO POSITION"
        rows.append({"ticker": ticker, "side": side, "target_weight": weight,
                     "price_inr": raw_price, "signed_target_value_inr": signed_value,
                     "target_exposure_inr": abs(signed_value), "target_shares": shares,
                     "action": action, "status": "READY"})
    result = pd.DataFrame(rows, columns=_COLUMNS)
    if result.empty:
        return result
    result["target_shares"] = result["target_shares"].astype("Int64")
    return result.sort_values("target_exposure_inr", ascending=False, na_position="last").reset_index(drop=True)
