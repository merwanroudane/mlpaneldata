"""Panel-data utilities and simulators."""
from __future__ import annotations
import numpy as np
import pandas as pd
from typing import Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------
def simulate_panel(
    n_units: int = 30,
    n_periods: int = 40,
    n_features: int = 5,
    rho_unit: float = 0.6,
    rho_time: float = 0.3,
    nonlinear: bool = True,
    binary: bool = False,
    sigma: float = 1.0,
    seed: Optional[int] = None,
) -> pd.DataFrame:
    """Simulate a balanced panel with unit FE, time FE, AR(1) errors and an
    optional non-linear component (used for testing hybrid estimators).

    The DGP follows
        y_it = alpha_i + gamma_t + X_it' beta + f(X_it) + eps_it
    where f is non-linear when ``nonlinear=True`` and eps_it follows AR(1)
    in time with cross-sectional dependence.
    """
    rng = np.random.default_rng(seed)
    N, T, K = n_units, n_periods, n_features
    # individual / time effects ------------------------------------------------
    alpha = rng.normal(0, 1, size=N)
    gamma = rng.normal(0, 0.5, size=T)
    beta  = rng.normal(0, 1, size=K)

    # regressors with cross-sectional + temporal correlation -------------------
    X = np.zeros((N, T, K))
    X[:, 0, :] = rng.normal(0, 1, size=(N, K))
    for t in range(1, T):
        X[:, t, :] = rho_time * X[:, t - 1, :] + rng.normal(0, 1, size=(N, K))
    # cross-sectional correlation
    common = rng.normal(0, 1, size=(T, K))
    X = X + rho_unit * common[None, :, :]

    # non-linear component -----------------------------------------------------
    if nonlinear:
        f = (
            np.tanh(X[:, :, 0])
            + 0.5 * X[:, :, 1] ** 2
            + np.sin(X[:, :, min(2, K - 1)])
            - 0.25 * X[:, :, min(3, K - 1)] * X[:, :, min(4, K - 1)]
        )
    else:
        f = np.zeros((N, T))

    # AR(1) errors -------------------------------------------------------------
    eps = np.zeros((N, T))
    eps[:, 0] = rng.normal(0, sigma, size=N)
    for t in range(1, T):
        eps[:, t] = 0.4 * eps[:, t - 1] + rng.normal(0, sigma, size=N)

    y = alpha[:, None] + gamma[None, :] + X @ beta + f + eps
    if binary:
        y = (y > np.median(y)).astype(float)

    # build DataFrame ----------------------------------------------------------
    rows = []
    for i in range(N):
        for t in range(T):
            row = {"unit": i, "time": t, "y": y[i, t]}
            for k in range(K):
                row[f"x{k+1}"] = X[i, t, k]
            rows.append(row)
    df = pd.DataFrame(rows)
    # NOTE: don't put numpy arrays in df.attrs — pandas comparisons in
    # ``concat`` then fail.  We expose them through a function attribute.
    simulate_panel.last_truth = dict(beta=beta, alpha=alpha, gamma=gamma)
    return df


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def balance_panel(df: pd.DataFrame, unit: str = "unit",
                  time: str = "time") -> pd.DataFrame:
    """Drop unit-time pairs that are not present for every period."""
    counts   = df.groupby(unit)[time].nunique()
    full     = counts.max()
    keep     = counts[counts == full].index
    return df[df[unit].isin(keep)].sort_values([unit, time]).reset_index(drop=True)


def lag_panel(df: pd.DataFrame, cols: Sequence[str], lags: int = 1,
              unit: str = "unit", time: str = "time") -> pd.DataFrame:
    """Add lagged columns by unit, sorted by time."""
    out = df.sort_values([unit, time]).copy()
    for c in cols:
        for l in range(1, lags + 1):
            out[f"{c}_lag{l}"] = out.groupby(unit)[c].shift(l)
    return out


def panel_describe(df: pd.DataFrame, unit: str = "unit",
                   time: str = "time") -> pd.DataFrame:
    """Summary about the panel structure."""
    info = {
        "n_obs"     : len(df),
        "n_units"   : df[unit].nunique(),
        "n_periods" : df[time].nunique(),
        "balanced"  : df.groupby(unit)[time].nunique().nunique() == 1,
        "min_T"     : df.groupby(unit)[time].nunique().min(),
        "max_T"     : df.groupby(unit)[time].nunique().max(),
    }
    return pd.Series(info, name="panel_info").to_frame()


def to_long_array(df: pd.DataFrame, y: str, X: Sequence[str], unit: str,
                  time: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return numpy arrays sorted by (unit, time)."""
    df = df.sort_values([unit, time])
    return (df[y].to_numpy(float), df[list(X)].to_numpy(float),
            df[unit].to_numpy(), df[time].to_numpy())


def to_3d(df: pd.DataFrame, y: str, X: Sequence[str], unit: str, time: str
          ) -> Tuple[np.ndarray, np.ndarray, list, list]:
    """Return Y (N,T) and X (N,T,K) tensors plus unit and time labels."""
    df = df.sort_values([unit, time])
    units   = sorted(df[unit].unique())
    periods = sorted(df[time].unique())
    N, T, K = len(units), len(periods), len(X)
    Y = np.full((N, T), np.nan)
    Xa = np.full((N, T, K), np.nan)
    u_idx = {u: i for i, u in enumerate(units)}
    t_idx = {t: j for j, t in enumerate(periods)}
    for _, r in df.iterrows():
        i, j = u_idx[r[unit]], t_idx[r[time]]
        Y[i, j]   = r[y]
        Xa[i, j]  = r[list(X)].values
    return Y, Xa, units, periods
