"""Diagnostics for fitted panel models — works for both linear and NN models.

* ``partial_derivatives`` — d y_hat / d x_k by autograd (NN) or coefficients
  (linear).  This is the *semi-structural* tool from paper 2.
* ``marginal_effects``    — partial derivatives at the mean.
* ``permutation_importance`` — model-agnostic feature importance.
* ``gradient_importance``    — gradient × input importance (NN only).
* ``unit_effects``        — recover unit-level fixed effects after fit.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import torch
from typing import Sequence, Optional, List


# ---------------------------------------------------------------------------
# Partial derivatives
# ---------------------------------------------------------------------------
def partial_derivatives(model, df: Optional[pd.DataFrame] = None,
                        eps: float = 1e-3) -> pd.DataFrame:
    """Return ∂y_hat/∂x_k at every observation.

    For neural models, autograd is used.  For linear models, the partial
    derivative is simply the coefficient (replicated across rows).
    """
    if df is None:
        df = model.df_
    Xn = model.X_names_

    # ----- linear --------------------------------------------------------
    if not getattr(model, "is_nn", False):
        out = pd.DataFrame(np.tile(model.params_.reindex(Xn).fillna(0).to_numpy(),
                                   (len(df), 1)),
                           columns=Xn, index=df.index)
        return out

    # ----- neural (DNNPanel) --------------------------------------------
    from .models.dnn_panel import DNNPanel
    from .models.inn       import INNPanel
    if isinstance(model, DNNPanel):
        d = df.sort_values([model.unit_, model.time_])
        X = d[Xn].to_numpy(float)
        Xn_arr = (X - model._mu_x) / model._sd_x
        u_id = pd.Series(d[model.unit_]).map(
            {uu: i for i, uu in enumerate(model.units_)}).fillna(0).to_numpy().astype(int)
        x_t = torch.tensor(Xn_arr, dtype=torch.float32, requires_grad=True)
        u_t = torch.tensor(u_id, dtype=torch.long)
        yhat = model.net_(x_t, u_t).sum()
        yhat.backward()
        # chain rule: d y / d x_raw = d y / d x_norm * 1 / sd_x
        grads = (x_t.grad.cpu().numpy() / model._sd_x[None, :])
        return pd.DataFrame(grads, columns=Xn, index=d.index)

    if isinstance(model, INNPanel):
        # Finite differences on the raw predict pipeline ----------------
        base = model.predict(df)
        out = np.zeros((len(base), len(Xn)))
        for k, name in enumerate(Xn):
            d2 = df.copy()
            d2[name] = d2[name] + eps
            out[:, k] = (model.predict(d2) - base) / eps
        # The INN drops first lags-1 obs per unit -> align
        idx = df.sort_values([model.unit_, model.time_]).index[-len(base):]
        return pd.DataFrame(out, columns=Xn, index=idx)

    # ----- HybridPanel ---------------------------------------------------
    from .models.hybrid import HybridPanel
    if isinstance(model, HybridPanel):
        lin = partial_derivatives(model.linear_, df)
        nn  = partial_derivatives(model.nn_,     df)
        nn  = nn.reindex(lin.index).fillna(0)
        return lin + nn

    raise NotImplementedError(f"partial_derivatives not implemented for {type(model)}")


def marginal_effects(model, df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Average of partial derivatives by unit and overall."""
    pd_df = partial_derivatives(model, df)
    overall = pd_df.mean().to_frame("avg_dydx").T
    if df is None:
        df = model.df_
    df_align = df.loc[pd_df.index]
    by_unit = pd_df.groupby(df_align[model.unit_]).mean()
    by_time = pd_df.groupby(df_align[model.time_]).mean()
    out = pd.concat([overall, by_unit, by_time], keys=["overall", "by_unit", "by_time"])
    return out


# ---------------------------------------------------------------------------
# Importance
# ---------------------------------------------------------------------------
def permutation_importance(model, df: Optional[pd.DataFrame] = None,
                           metric: str = "rmse",
                           n_repeats: int = 5,
                           random_state: int = 0) -> pd.Series:
    if df is None:
        df = model.df_
    rng = np.random.default_rng(random_state)
    yhat0 = model.predict(df)
    y_arr = df.sort_values([model.unit_, model.time_])[model.y_name_].to_numpy(float)[: len(yhat0)]
    base = _metric(y_arr, yhat0, metric)
    out = {}
    for c in model.X_names_:
        deltas = []
        for _ in range(n_repeats):
            d = df.copy()
            d[c] = rng.permutation(d[c].to_numpy())
            yhat = model.predict(d)
            deltas.append(_metric(y_arr, yhat, metric) - base)
        out[c] = float(np.mean(deltas))
    return pd.Series(out, name=f"perm_imp_{metric}").sort_values(ascending=False)


def gradient_importance(model, df: Optional[pd.DataFrame] = None) -> pd.Series:
    """Mean |gradient × input| importance (NN models only)."""
    if not getattr(model, "is_nn", False):
        return pd.Series(np.abs(model.params_.reindex(model.X_names_).fillna(0).to_numpy()),
                         index=model.X_names_, name="abs_coef").sort_values(ascending=False)
    pd_df = partial_derivatives(model, df)
    if df is None:
        df = model.df_
    df = df.loc[pd_df.index]
    impact = (pd_df.values * df[model.X_names_].to_numpy(float)).__abs__().mean(axis=0)
    return pd.Series(impact, index=model.X_names_, name="grad_x_input"
                     ).sort_values(ascending=False)


def unit_effects(model) -> pd.Series:
    """Return per-unit fixed effects (mean of residual + linear contribution)."""
    df = model.df_.copy()
    df["_yhat"] = pd.Series(model.fitted_, index=df.index[: len(model.fitted_)])
    df["_resid"] = df[model.y_name_] - df["_yhat"]
    return df.groupby(model.unit_)["_resid"].mean().rename("unit_effect")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _metric(y, yhat, name):
    if name == "rmse":
        return float(np.sqrt(np.mean((y - yhat) ** 2)))
    if name == "mae":
        return float(np.mean(np.abs(y - yhat)))
    if name == "r2":
        ss_res = float(np.sum((y - yhat) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        return 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    raise ValueError(f"unknown metric {name}")
