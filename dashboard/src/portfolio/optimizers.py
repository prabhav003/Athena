"""Robust long-only and long-short portfolio allocation methods."""

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.optimize import minimize
from scipy.spatial.distance import squareform


def _covar_matrix(returns: pd.DataFrame) -> np.ndarray:
    n = returns.shape[1]
    if n == 0:
        return np.empty((0, 0))
    values = returns.replace([np.inf, -np.inf], np.nan)
    cov = values.cov().to_numpy(dtype=float)
    cov = np.nan_to_num(cov, nan=0.0, posinf=0.0, neginf=0.0)
    cov = (cov + cov.T) / 2.0
    # Shrink toward a positive diagonal matrix; this stabilizes flat/collinear samples.
    diagonal = np.maximum(np.diag(cov), 1e-8)
    cov = 0.9 * cov + 0.1 * np.diag(diagonal) + 1e-8 * np.eye(n)
    return cov


def _normalize_weights(weights: np.ndarray, allow_short: bool) -> np.ndarray:
    weights = np.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0)
    if allow_short:
        gross = np.abs(weights).sum()
        return weights / gross if gross > 1e-12 else np.repeat(1.0 / len(weights), len(weights))
    weights = np.clip(weights, 0.0, None)
    total = weights.sum()
    return weights / total if total > 1e-12 else np.repeat(1.0 / len(weights), len(weights))


def _normalize_net_weights(weights: np.ndarray, gross_limit: float = 1.5) -> np.ndarray:
    """Normalize short-enabled weights to net exposure 1 and gross <= gross_limit."""
    values = np.nan_to_num(np.asarray(weights, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    if values.size == 0:
        return values
    long_gross = float(np.clip(values, 0.0, None).sum())
    short_gross = float(np.clip(-values, 0.0, None).sum())
    net = long_gross - short_gross
    if long_gross <= 1e-12 or net <= 1e-12:
        return np.repeat(1.0 / len(values), len(values))
    net_scaled = values / net
    if np.abs(net_scaled).sum() <= gross_limit + 1e-12:
        return net_scaled
    # For net exposure 1, gross exposure G means short exposure (G - 1) / 2.
    target_short = max((gross_limit - 1.0) / 2.0, 0.0)
    target_long = 1.0 + target_short
    long_weights = np.clip(values, 0.0, None)
    short_weights = np.clip(-values, 0.0, None)
    long_weights *= target_long / long_gross
    if short_gross > 0:
        short_weights *= target_short / short_gross
    return long_weights - short_weights


def _hrp(cov: np.ndarray, corr: np.ndarray) -> np.ndarray:
    n = cov.shape[0]
    if n == 1:
        return np.ones(1)
    distance = np.sqrt(np.clip(0.5 * (1.0 - corr), 0.0, 1.0))
    distance = (distance + distance.T) / 2.0
    np.fill_diagonal(distance, 0.0)
    tree = linkage(squareform(distance, checks=False), method="single")
    order = leaves_list(tree)
    weights = np.ones(n)
    clusters = [order]
    while clusters:
        split_clusters = []
        for cluster in clusters:
            if len(cluster) <= 1:
                continue
            mid = len(cluster) // 2
            left, right = cluster[:mid], cluster[mid:]

            def variance(indices: np.ndarray) -> float:
                sub = cov[np.ix_(indices, indices)]
                ivp = 1.0 / np.maximum(np.diag(sub), 1e-12)
                ivp /= ivp.sum()
                return max(float(ivp @ sub @ ivp), 1e-12)

            v_left, v_right = variance(left), variance(right)
            alpha = 1.0 - v_left / (v_left + v_right)
            weights[left] *= alpha
            weights[right] *= 1.0 - alpha
            split_clusters.extend([left, right])
        clusters = split_clusters
    return weights / weights.sum()


def optimize_weights(
    returns_df: pd.DataFrame, method: str = "risk_parity", allow_short: bool = False,
    rf_annual: float = 0.06,
) -> pd.Series:
    """Compute normalized weights using equal, M-V, Kelly, IVP, or HRP methods."""
    clean = returns_df.replace([np.inf, -np.inf], np.nan).dropna(axis=1, how="all").fillna(0.0)
    cols = list(clean.columns)
    n = len(cols)
    if n == 0:
        return pd.Series(dtype=float, name="weight")
    equal = np.repeat(1.0 / n, n)
    mu = clean.mean().to_numpy(dtype=float)
    cov = _covar_matrix(clean)
    rf_daily = (1.0 + rf_annual) ** (1.0 / 252.0) - 1.0
    if method == "equal_weight":
        weights = equal
    elif method in {"min_vol", "max_sharpe"}:
        epsilon = 1e-12
        if allow_short:
            # Fix net investment at 100%; cap gross exposure using a differentiable
            # approximation to the L1 norm, avoiding SLSQP's abs() kink at zero.
            gross_limit = 1.5
            smooth_epsilon = 1e-6
            smooth_abs = lambda w: np.sqrt(w * w + smooth_epsilon * smooth_epsilon) - smooth_epsilon
            constraints = [
                {"type": "eq", "fun": lambda w: np.sum(w) - 1.0, "jac": lambda w: np.ones_like(w)},
                {"type": "ineq", "fun": lambda w: gross_limit - np.sum(smooth_abs(w)),
                 "jac": lambda w: -w / np.sqrt(w * w + smooth_epsilon * smooth_epsilon)},
            ]
            bounds = [(-1.0, 1.0)] * n
            initial = equal
        else:
            constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0, "jac": lambda w: np.ones_like(w)}]
            bounds = [(0.0, 1.0)] * n
            initial = equal

        def variance(w: np.ndarray) -> float:
            return float(w @ cov @ w)

        def min_vol_objective(w: np.ndarray) -> float:
            return float(np.sqrt(variance(w) + epsilon))

        def max_sharpe_objective(w: np.ndarray) -> float:
            volatility = np.sqrt(variance(w) + epsilon)
            return -float((w @ mu - rf_daily) / volatility)

        objective = min_vol_objective if method == "min_vol" else max_sharpe_objective
        result = minimize(objective, initial, method="SLSQP", bounds=bounds,
                          constraints=constraints, options={"maxiter": 500, "ftol": 1e-10})
        weights = result.x if result.success and np.all(np.isfinite(result.x)) else equal
    elif method == "kelly_half":
        try:
            raw = np.linalg.solve(cov, mu) * 0.5
        except np.linalg.LinAlgError:
            raw = np.linalg.pinv(cov) @ mu * 0.5
        weights = _normalize_net_weights(raw) if allow_short else _normalize_weights(raw, False)
    elif method == "risk_parity":
        inv_var = 1.0 / np.maximum(np.diag(cov), 1e-12)
        weights = inv_var / inv_var.sum()
    elif method == "hrp":
        corr = clean.corr().replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=float)
        corr = np.clip((corr + corr.T) / 2.0, -1.0, 1.0)
        np.fill_diagonal(corr, 1.0)
        weights = _hrp(cov, corr)
    else:
        raise ValueError(f"Unknown optimization method: {method}")
    weights = np.asarray(weights, dtype=float)
    if allow_short:
        weights = _normalize_net_weights(weights)
    else:
        weights = _normalize_weights(weights, False)
    return pd.Series(weights, index=cols, name="weight")
