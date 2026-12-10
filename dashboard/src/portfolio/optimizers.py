"""Long-only portfolio allocation methods."""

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


def _normalize_weights(weights: np.ndarray) -> np.ndarray:
    weights = np.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0)
    weights = np.clip(weights, 0.0, None)
    total = weights.sum()
    return weights / total if total > 1e-12 else np.repeat(1.0 / len(weights), len(weights))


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
    returns_df: pd.DataFrame, method: str = "risk_parity", rf_annual: float = 0.06,
) -> pd.Series:
    """Compute non-negative weights summing to one using a supported allocator."""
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
        constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0, "jac": lambda w: np.ones_like(w)}]
        bounds = [(0.0, 1.0)] * n

        def variance(w: np.ndarray) -> float:
            return float(w @ cov @ w)

        def min_vol_objective(w: np.ndarray) -> float:
            return float(np.sqrt(variance(w) + epsilon))

        def max_sharpe_objective(w: np.ndarray) -> float:
            volatility = np.sqrt(variance(w) + epsilon)
            return -float((w @ mu - rf_daily) / volatility)

        objective = min_vol_objective if method == "min_vol" else max_sharpe_objective
        result = minimize(objective, equal, method="SLSQP", bounds=bounds,
                          constraints=constraints, options={"maxiter": 500, "ftol": 1e-10})
        weights = result.x if result.success and np.all(np.isfinite(result.x)) else equal
    elif method == "kelly_half":
        try:
            raw = np.linalg.solve(cov, mu) * 0.5
        except np.linalg.LinAlgError:
            raw = np.linalg.pinv(cov) @ mu * 0.5
        weights = _normalize_weights(raw)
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
    weights = _normalize_weights(np.asarray(weights, dtype=float))
    return pd.Series(weights, index=cols, name="weight")
