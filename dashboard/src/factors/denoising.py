"""Causal Kalman and wavelet filters for visualization and signal exploration."""

import numpy as np
import pandas as pd

try:
    import pywt
except ImportError:  # The dashboard can still start without the optional filter.
    pywt = None

try:
    from pykalman import KalmanFilter
except ImportError:  # The dashboard can still start without the optional filter.
    KalmanFilter = None


def available_filters() -> set[str]:
    """Return the denoising filters whose optional dependency is installed."""
    available = set()
    if KalmanFilter is not None:
        available.add("kalman")
    if pywt is not None:
        available.add("wavelet")
    return available


def denoise_kalman(series: pd.Series, transition_cov: float = 0.01, obs_cov: float = 1.0) -> pd.Series:
    """Apply a forward-only 1D Kalman filter while preserving missing locations."""
    if KalmanFilter is None:
        raise RuntimeError("Kalman denoising requires pykalman; install it with `pip install pykalman`.")
    valid = series.dropna()
    if len(valid) < 5:
        return series.copy()
    kf = KalmanFilter(transition_matrices=[1.0], observation_matrices=[1.0],
                      initial_state_mean=float(valid.iloc[0]), initial_state_covariance=1.0,
                      observation_covariance=max(float(obs_cov), 1e-12),
                      transition_covariance=max(float(transition_cov), 1e-12))
    means, _ = kf.filter(valid.to_numpy(dtype=float))
    result = pd.Series(means.ravel(), index=valid.index).reindex(series.index)
    return result


def denoise_wavelet(series: pd.Series, wavelet: str = "db6", threshold_scale: float = 0.2) -> pd.Series:
    """Wavelet soft-threshold smoother; reconstructed edge values are length-aligned."""
    if pywt is None:
        raise RuntimeError("Wavelet denoising requires PyWavelets; install it with `pip install PyWavelets`.")
    valid = series.dropna()
    if len(valid) < 16 or threshold_scale < 0:
        return series.copy()
    values = valid.to_numpy(dtype=float)
    coeffs = pywt.wavedec(values, wavelet=wavelet, mode="symmetric")
    detail = coeffs[-1]
    sigma = np.median(np.abs(detail - np.median(detail))) / 0.6745 if len(detail) else 0.0
    threshold = float(threshold_scale) * sigma * np.sqrt(2.0 * np.log(max(len(values), 2)))
    coeffs[1:] = [pywt.threshold(c, threshold, mode="soft") for c in coeffs[1:]]
    reconstructed = pywt.waverec(coeffs, wavelet=wavelet, mode="symmetric")[:len(values)]
    return pd.Series(reconstructed, index=valid.index).reindex(series.index)

