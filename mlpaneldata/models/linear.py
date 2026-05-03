"""Classical linear panel-data estimators.

All estimators follow the same scikit-learn-style API
(``.fit(df, y, X, unit, time)`` -> ``.predict(df)``) and expose
``.params_``, ``.bse_``, ``.tvalues_``, ``.pvalues_``, ``.fitted_``,
``.resid_``, ``.r2_``, ``.aic_``, ``.bic_`` so the rest of the package
(tests, plots, tables) can treat them uniformly.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import stats
from typing import Sequence, Optional, Dict, Any

from ..utils import (add_const, within_demean, two_way_demean,
                     r2, adj_r2, aic_bic)


# ---------------------------------------------------------------------------
# Base
# ---------------------------------------------------------------------------
class _PanelBase:
    name = "PanelBase"

    def __init__(self):
        self.params_  : Optional[pd.Series] = None
        self.bse_     : Optional[pd.Series] = None
        self.tvalues_ : Optional[pd.Series] = None
        self.pvalues_ : Optional[pd.Series] = None
        self.fitted_  : Optional[np.ndarray] = None
        self.resid_   : Optional[np.ndarray] = None
        self.r2_      : Optional[float] = None
        self.adj_r2_  : Optional[float] = None
        self.aic_     : Optional[float] = None
        self.bic_     : Optional[float] = None
        self.n_obs_   : Optional[int] = None
        self.k_       : Optional[int] = None
        self.unit_    : Optional[str] = None
        self.time_    : Optional[str] = None
        self.X_names_ : Optional[list] = None
        self.y_name_  : Optional[str] = None
        self.df_      : Optional[pd.DataFrame] = None
        self.is_nn    : bool = False

    # ----- shared OLS engine -------------------------------------------------
    def _ols(self, y: np.ndarray, X: np.ndarray, names: list,
             dof_adj: int = 0) -> Dict[str, Any]:
        XtX_inv = np.linalg.pinv(X.T @ X)
        beta    = XtX_inv @ X.T @ y
        yhat    = X @ beta
        resid   = y - yhat
        n, k    = X.shape
        sigma2  = float(resid @ resid) / max(n - k - dof_adj, 1)
        cov     = sigma2 * XtX_inv
        se      = np.sqrt(np.diag(cov))
        df_resid = max(n - k - dof_adj, 1)
        t       = beta / np.where(se > 0, se, np.nan)
        p       = 2 * (1 - stats.t.cdf(np.abs(t), df_resid))
        return dict(beta=beta, se=se, t=t, p=p, yhat=yhat, resid=resid,
                    cov=cov, sigma2=sigma2, df_resid=df_resid, names=names)

    # ----- finalize ----------------------------------------------------------
    def _finalize(self, fit, y, k_used: int):
        self.params_  = pd.Series(fit["beta"], index=fit["names"])
        self.bse_     = pd.Series(fit["se"],   index=fit["names"])
        self.tvalues_ = pd.Series(fit["t"],    index=fit["names"])
        self.pvalues_ = pd.Series(fit["p"],    index=fit["names"])
        self.fitted_  = fit["yhat"]
        self.resid_   = fit["resid"]
        self.cov_     = fit["cov"]
        self.sigma2_  = fit["sigma2"]
        self.r2_      = r2(y, fit["yhat"])
        self.adj_r2_  = adj_r2(y, fit["yhat"], k_used)
        self.aic_, self.bic_ = aic_bic(fit["resid"], k_used)
        self.n_obs_   = len(y)
        self.k_       = k_used

    # ----- public ------------------------------------------------------------
    def summary(self) -> str:
        from tabulate import tabulate
        rows = [(n, f"{b:.4f}", f"{s:.4f}", f"{t:.3f}", f"{p:.4f}")
                for n, b, s, t, p in zip(
                    self.params_.index, self.params_, self.bse_,
                    self.tvalues_, self.pvalues_)]
        out = [f"{self.name}",
               f"  N = {self.n_obs_}, k = {self.k_}",
               f"  R^2 = {self.r2_:.4f}, adj R^2 = {self.adj_r2_:.4f}",
               f"  AIC = {self.aic_:.2f}, BIC = {self.bic_:.2f}",
               tabulate(rows, headers=["var", "coef", "se", "t", "p"],
                        tablefmt="github")]
        return "\n".join(out)


# ---------------------------------------------------------------------------
# Pooled OLS
# ---------------------------------------------------------------------------
class PooledOLS(_PanelBase):
    name = "Pooled OLS"

    def __init__(self, add_constant: bool = True):
        super().__init__()
        self.add_constant = add_constant

    def fit(self, df, y, X, unit="unit", time="time"):
        self.df_, self.y_name_, self.X_names_ = df.copy(), y, list(X)
        self.unit_, self.time_ = unit, time
        Y     = df[y].to_numpy(float)
        Xm    = df[list(X)].to_numpy(float)
        names = list(X)
        if self.add_constant:
            Xm = add_const(Xm)
            names = ["const"] + names
        fit = self._ols(Y, Xm, names)
        self._finalize(fit, Y, k_used=len(names))
        return self

    def predict(self, df):
        Xm = df[self.X_names_].to_numpy(float)
        if self.add_constant:
            Xm = add_const(Xm)
        return Xm @ self.params_.values


# ---------------------------------------------------------------------------
# Fixed Effects (within)
# ---------------------------------------------------------------------------
class FixedEffects(_PanelBase):
    name = "Fixed Effects (within)"

    def __init__(self, entity_effects: bool = True,
                 time_effects: bool = False):
        super().__init__()
        self.entity_effects = entity_effects
        self.time_effects   = time_effects

    def fit(self, df, y, X, unit="unit", time="time"):
        self.df_, self.y_name_, self.X_names_ = df.copy(), y, list(X)
        self.unit_, self.time_ = unit, time
        Y, Xm = df[y].to_numpy(float), df[list(X)].to_numpy(float)
        u, t  = df[unit].to_numpy(), df[time].to_numpy()
        if self.entity_effects and self.time_effects:
            Y2 = two_way_demean(Y, u, t)
            Xm2 = np.column_stack([two_way_demean(Xm[:, k], u, t)
                                   for k in range(Xm.shape[1])])
            dof_adj = df[unit].nunique() + df[time].nunique() - 1
        elif self.entity_effects:
            Y2 = within_demean(Y, u)
            Xm2 = np.column_stack([within_demean(Xm[:, k], u)
                                   for k in range(Xm.shape[1])])
            dof_adj = df[unit].nunique()
        elif self.time_effects:
            Y2 = within_demean(Y, t)
            Xm2 = np.column_stack([within_demean(Xm[:, k], t)
                                   for k in range(Xm.shape[1])])
            dof_adj = df[time].nunique()
        else:
            Y2, Xm2, dof_adj = Y, Xm, 0
        fit = self._ols(Y2, Xm2, list(X), dof_adj=dof_adj)
        # add per-unit fixed effects (alpha_i = mean(y_i) - mean(X_i) beta) ---
        if self.entity_effects:
            ybar = pd.Series(Y).groupby(u).transform("mean").to_numpy()
            xbar = np.column_stack([pd.Series(Xm[:, k]).groupby(u).transform("mean")
                                    for k in range(Xm.shape[1])])
            fit["yhat"]  = ybar + (Xm - xbar) @ fit["beta"]
            fit["resid"] = Y - fit["yhat"]
        self._finalize(fit, Y, k_used=len(self.X_names_) + dof_adj)
        return self

    def predict(self, df):
        Xm = df[self.X_names_].to_numpy(float)
        u  = df[self.unit_].to_numpy()
        # use unit means from training data ----------------------------------
        train = self.df_
        ybar = train.groupby(self.unit_)[self.y_name_].mean()
        xbar = train.groupby(self.unit_)[self.X_names_].mean()
        ybar_v = ybar.reindex(u).to_numpy()
        xbar_v = xbar.reindex(u).to_numpy()
        return ybar_v + (Xm - xbar_v) @ self.params_.values


# ---------------------------------------------------------------------------
# Random Effects (Swamy–Arora)
# ---------------------------------------------------------------------------
class RandomEffects(_PanelBase):
    name = "Random Effects (Swamy–Arora)"

    def fit(self, df, y, X, unit="unit", time="time"):
        self.df_, self.y_name_, self.X_names_ = df.copy(), y, list(X)
        self.unit_, self.time_ = unit, time
        Y, Xm = df[y].to_numpy(float), df[list(X)].to_numpy(float)
        u     = df[unit].to_numpy()
        # within
        Yw  = within_demean(Y, u)
        Xw  = np.column_stack([within_demean(Xm[:, k], u)
                               for k in range(Xm.shape[1])])
        b_w = np.linalg.pinv(Xw.T @ Xw) @ Xw.T @ Yw
        e_w = Yw - Xw @ b_w
        sig_e = float(e_w @ e_w) / max(len(Y) - df[unit].nunique() - Xm.shape[1], 1)
        # between
        df_b = df.groupby(unit)[[y] + list(X)].mean().reset_index()
        Yb   = df_b[y].to_numpy(float)
        Xb   = add_const(df_b[list(X)].to_numpy(float))
        b_b  = np.linalg.pinv(Xb.T @ Xb) @ Xb.T @ Yb
        e_b  = Yb - Xb @ b_b
        Tbar = df.groupby(unit).size().mean()
        sig_b = float(e_b @ e_b) / max(len(Yb) - Xm.shape[1] - 1, 1)
        sig_u = max(sig_b - sig_e / Tbar, 0.0)
        theta = 1.0 - np.sqrt(sig_e / (Tbar * sig_u + sig_e)) if (Tbar * sig_u + sig_e) > 0 else 0.0
        # quasi-demean
        ybar = pd.Series(Y).groupby(u).transform("mean").to_numpy()
        xbar = np.column_stack([pd.Series(Xm[:, k]).groupby(u).transform("mean")
                                for k in range(Xm.shape[1])])
        Yq = Y - theta * ybar
        Xq = Xm - theta * xbar
        Xq = np.column_stack([np.full(len(Yq), 1 - theta), Xq])
        names = ["const"] + list(X)
        fit = self._ols(Yq, Xq, names)
        # back-transform fitted values to level
        fit["yhat"]  = add_const(Xm) @ fit["beta"]
        fit["resid"] = Y - fit["yhat"]
        self.theta_  = float(theta)
        self.sigma_u_ = float(np.sqrt(sig_u))
        self.sigma_e_ = float(np.sqrt(sig_e))
        self._finalize(fit, Y, k_used=len(names))
        return self

    def predict(self, df):
        Xm = add_const(df[self.X_names_].to_numpy(float))
        return Xm @ self.params_.values


# ---------------------------------------------------------------------------
# Mundlak
# ---------------------------------------------------------------------------
class Mundlak(_PanelBase):
    name = "Mundlak (CRE)"

    def fit(self, df, y, X, unit="unit", time="time"):
        self.df_, self.y_name_, self.X_names_ = df.copy(), y, list(X)
        self.unit_, self.time_ = unit, time
        means = df.groupby(unit)[list(X)].transform("mean")
        means.columns = [f"mean_{c}" for c in X]
        Z      = pd.concat([df[list(X)].reset_index(drop=True),
                            means.reset_index(drop=True)], axis=1)
        names  = ["const"] + Z.columns.tolist()
        Y      = df[y].to_numpy(float)
        Xm     = add_const(Z.to_numpy(float))
        fit    = self._ols(Y, Xm, names)
        self._finalize(fit, Y, k_used=len(names))
        return self

    def predict(self, df):
        means = df.groupby(self.unit_)[self.X_names_].transform("mean")
        means.columns = [f"mean_{c}" for c in self.X_names_]
        Z = pd.concat([df[self.X_names_].reset_index(drop=True),
                       means.reset_index(drop=True)], axis=1)
        Xm = add_const(Z.to_numpy(float))
        return Xm @ self.params_.values


# ---------------------------------------------------------------------------
# First Differences
# ---------------------------------------------------------------------------
class FirstDifferences(_PanelBase):
    name = "First Differences"

    def fit(self, df, y, X, unit="unit", time="time"):
        self.df_, self.y_name_, self.X_names_ = df.copy(), y, list(X)
        self.unit_, self.time_ = unit, time
        d = df.sort_values([unit, time]).copy()
        for c in [y] + list(X):
            d[f"d_{c}"] = d.groupby(unit)[c].diff()
        d = d.dropna()
        Y = d[f"d_{y}"].to_numpy(float)
        Xm = d[[f"d_{c}" for c in X]].to_numpy(float)
        fit = self._ols(Y, Xm, list(X))
        self._finalize(fit, Y, k_used=len(X))
        return self

    def predict(self, df):
        d = df.sort_values([self.unit_, self.time_]).copy()
        for c in [self.y_name_] + self.X_names_:
            d[f"d_{c}"] = d.groupby(self.unit_)[c].diff()
        d = d.dropna()
        Xm = d[[f"d_{c}" for c in self.X_names_]].to_numpy(float)
        return Xm @ self.params_.values
