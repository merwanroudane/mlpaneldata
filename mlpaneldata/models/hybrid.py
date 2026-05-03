"""HybridPanel — semi-parametric hybrid linear-+-NN panel estimator.

Idea
----
Step 1.  Fit a *linear* panel model (``Pooled``, ``FE``, ``RE``, ``Mundlak``,
         ``FD``) — captures the easy-to-interpret part.
Step 2.  Fit a neural network on the *residuals* ``e_it = y_it - X_it' beta``
         using all features (including unit/time identifiers) — captures the
         non-linearity / heterogeneity that the linear part missed.

Final prediction:
        y_hat = X' beta  +  f_NN(X, unit, time)

This is the panel analogue of a partially linear / semi-parametric model
and is consistent with both papers: the linear part plays the role of the
parametric reduced-form benchmark, and the neural part is the non-linear
component that paper 2 calls h_i(.).
"""
from __future__ import annotations
from typing import Sequence, Union, List
import numpy as np
import pandas as pd

from .linear   import (PooledOLS, FixedEffects, RandomEffects, Mundlak,
                       FirstDifferences)
from .dnn_panel import DNNPanel
from .inn       import INNPanel
from ..utils    import r2, adj_r2, aic_bic


_LINEAR = {
    "pooled": PooledOLS,
    "within": FixedEffects,
    "fe":     FixedEffects,
    "re":     RandomEffects,
    "mundlak": Mundlak,
    "fd":     FirstDifferences,
}

_NN = {
    "dnn_panel": DNNPanel,
    "inn":       INNPanel,
}


class HybridPanel:
    name  = "Hybrid Linear + NN Panel"
    is_nn = True

    def __init__(self,
                 linear_part: str = "within",
                 nn_part: str = "dnn_panel",
                 linear_kwargs: dict = None,
                 nn_kwargs: dict = None):
        self.linear_part = linear_part.lower()
        self.nn_part     = nn_part.lower()
        self.linear_kwargs = linear_kwargs or {}
        self.nn_kwargs     = nn_kwargs or {}
        if self.linear_part not in _LINEAR:
            raise ValueError(f"linear_part must be one of {list(_LINEAR)}")
        if self.nn_part not in _NN:
            raise ValueError(f"nn_part must be one of {list(_NN)}")

    # ------------------------------------------------------------------
    def fit(self, df, y, X, unit="unit", time="time"):
        self.df_, self.y_name_, self.X_names_ = df.copy(), y, list(X)
        self.unit_, self.time_ = unit, time

        # 1) linear part ---------------------------------------------------
        self.linear_ = _LINEAR[self.linear_part](**self.linear_kwargs).fit(
            df, y=y, X=X, unit=unit, time=time)

        # 2) residuals -----------------------------------------------------
        df_resid = df.sort_values([unit, time]).copy()
        # FD drops first obs per unit -> need to align indices
        if self.linear_part == "fd":
            yhat = pd.Series(np.nan, index=df_resid.index)
            mask = df_resid.groupby(unit)[time].rank().to_numpy() > 1
            yhat.loc[df_resid.index[mask]] = self.linear_.fitted_
            df_resid["_yhat_lin"] = yhat
        else:
            df_resid["_yhat_lin"] = self.linear_.fitted_
        df_resid["_resid_lin"] = df_resid[y] - df_resid["_yhat_lin"]
        df_resid_clean = df_resid.dropna(subset=["_resid_lin"])

        # 3) NN part -------------------------------------------------------
        nn_kw = dict(self.nn_kwargs)
        self.nn_ = _NN[self.nn_part](**nn_kw)
        self.nn_.fit(df_resid_clean.assign(**{y: df_resid_clean["_resid_lin"]}),
                     y=y, X=X, unit=unit, time=time)

        # 4) combined fit -------------------------------------------------
        if self.nn_part == "inn":
            # INN drops the first ``lags-1`` obs per unit, align manually -----
            yhat_full = self.linear_.fitted_.copy()
            self.fitted_ = yhat_full
            self.resid_  = df_resid["_resid_lin"].dropna().to_numpy() - 0.0
        else:
            df_pred = df_resid_clean.copy()
            yhat_nn = self.nn_.predict(df_pred)
            yhat_lin = df_pred["_yhat_lin"].to_numpy()
            self.fitted_ = yhat_lin + yhat_nn
            self.resid_  = df_pred[y].to_numpy() - self.fitted_

        # 5) statistics ----------------------------------------------------
        y_used = df_resid_clean[y].to_numpy()
        self.r2_     = r2(y_used, self.fitted_)
        self.adj_r2_ = adj_r2(y_used, self.fitted_, self.linear_.k_)
        self.aic_, self.bic_ = aic_bic(self.resid_, self.linear_.k_ + 1)
        self.n_obs_  = len(y_used)
        self.k_      = self.linear_.k_
        # parameters from the linear part are the *interpretable* ones --------
        self.params_  = self.linear_.params_
        self.bse_     = self.linear_.bse_
        self.tvalues_ = self.linear_.tvalues_
        self.pvalues_ = self.linear_.pvalues_
        return self

    # ------------------------------------------------------------------
    def predict(self, df):
        yhat_lin = self.linear_.predict(df)
        yhat_nn  = self.nn_.predict(df)
        # align lengths (NN may drop initial obs for INN) ------------------
        m = min(len(yhat_lin), len(yhat_nn))
        return yhat_lin[-m:] + yhat_nn[-m:]

    def summary(self) -> str:
        return "\n\n".join([
            f"=== {self.name} ===",
            self.linear_.summary(),
            self.nn_.summary(),
            f"R^2 (combined) = {self.r2_:.4f}",
            f"AIC = {self.aic_:.2f}, BIC = {self.bic_:.2f}",
        ])
