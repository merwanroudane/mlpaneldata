"""Internal utilities."""
from __future__ import annotations
import numpy as np
import pandas as pd


def add_const(X: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(len(X)), X])


def within_demean(values: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Within (unit) demeaning."""
    s = pd.Series(values).groupby(groups).transform("mean")
    return values - s.to_numpy()


def two_way_demean(values: np.ndarray, unit: np.ndarray,
                   time: np.ndarray) -> np.ndarray:
    s   = pd.Series(values)
    mu  = s.mean()
    return (values
            - s.groupby(unit).transform("mean").to_numpy()
            - s.groupby(time).transform("mean").to_numpy()
            + mu)


def safe_log_likelihood(resid: np.ndarray) -> float:
    n = len(resid)
    rss = float(np.sum(resid ** 2))
    return -0.5 * n * (np.log(2 * np.pi) + np.log(rss / n) + 1.0)


def aic_bic(resid: np.ndarray, k: int) -> tuple[float, float]:
    n = len(resid)
    ll = safe_log_likelihood(resid)
    return 2 * k - 2 * ll, np.log(n) * k - 2 * ll


def r2(y: np.ndarray, yhat: np.ndarray) -> float:
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan


def adj_r2(y: np.ndarray, yhat: np.ndarray, k: int) -> float:
    n = len(y)
    return 1.0 - (1 - r2(y, yhat)) * (n - 1) / max(n - k - 1, 1)


def pseudo_r2(y: np.ndarray, yhat: np.ndarray) -> float:
    """McFadden pseudo R^2 for binary outcomes."""
    p = np.clip(yhat, 1e-7, 1 - 1e-7)
    ll  = np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))
    p0  = np.mean(y)
    ll0 = len(y) * (p0 * np.log(p0) + (1 - p0) * np.log(1 - p0))
    return 1.0 - ll / ll0 if ll0 != 0 else np.nan
