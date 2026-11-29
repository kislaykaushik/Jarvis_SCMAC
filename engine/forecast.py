"""3-month forecasting with uncertainty bands (vectorised over all customers).

Method: damped linear trend. For each series we fit a least-squares line to the last `window` months,
blend the fitted level with the last actual, and project the slope forward with damping phi^k so trends
flatten out instead of running away. The band widens with sqrt(horizon) using the in-window residual std.
Simple, fast (5,000 customers in milliseconds), explainable - a good baseline for a prototype.
"""
from dataclasses import dataclass

import numpy as np

Z80 = 1.2816   # 80% prediction interval


@dataclass
class Forecast:
    mean: np.ndarray    # (n, horizon)
    lo: np.ndarray
    hi: np.ndarray
    slope: np.ndarray   # (n,) monthly trend used (before damping)


def damped_trend(Y: np.ndarray, horizon: int = 3, window: int = 6, phi: float = 0.85,
                 nonneg: bool = True) -> Forecast:
    Y = np.atleast_2d(np.asarray(Y, dtype=float))
    w = min(window, Y.shape[1])
    y = Y[:, -w:]
    x = np.arange(w) - (w - 1) / 2
    slope = (y * x).sum(1) / (x ** 2).sum()
    intercept = y.mean(1)
    fitted = intercept[:, None] + slope[:, None] * x[None, :]
    resid_sd = np.sqrt(((y - fitted) ** 2).sum(1) / max(1, w - 2))
    level = 0.5 * fitted[:, -1] + 0.5 * y[:, -1]
    steps = np.cumsum(phi ** np.arange(1, horizon + 1))
    mean = level[:, None] + slope[:, None] * steps[None, :]
    band = Z80 * resid_sd[:, None] * np.sqrt(np.arange(1, horizon + 1))[None, :]
    lo, hi = mean - band, mean + band
    if nonneg:
        mean, lo, hi = np.clip(mean, 0, None), np.clip(lo, 0, None), np.clip(hi, 0, None)
    return Forecast(mean, lo, hi, slope)


def pct_change(current: np.ndarray, future: np.ndarray) -> np.ndarray:
    current = np.asarray(current, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(current > 0, (future / current - 1) * 100, 0.0)
    return np.round(out, 1)
