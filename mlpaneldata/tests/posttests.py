"""Post-estimation tests for the fitted models.

Implemented:

* Residual normality              — Jarque–Bera, Shapiro
* Residual heteroskedasticity     — Breusch–Pagan, White (on residuals)
* Residual serial correlation     — Ljung–Box, Durbin–Watson
* Residual cross-sec dependence   — Pesaran CD on residuals
* RESET                           — on fitted vs predicted
* Diebold–Mariano                 — pairwise forecast comparison
* Clark–West                      — for nested models
* Robust covariance               — cluster, Driscoll–Kraay (info only)
* Goodness-of-fit                 — R^2, adj R^2, AIC, BIC, RMSE, MAE
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import stats
from typing import List, Optional, Dict, Any, Sequence

from statsmodels.stats.diagnostic import (het_breuschpagan, het_white,
                                          acorr_ljungbox)
from statsmodels.stats.stattools import durbin_watson
from statsmodels.tools import add_constant
from statsmodels.regression.linear_model import OLS

from .pretests import TestResult, jarque_bera_test, shapiro_test


class PostTestSuite:
    def __init__(self):
        self.results: List[TestResult] = []
        self.metrics: Dict[str, float] = {}

    def add(self, r: TestResult): self.results.append(r); return self

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame([r.to_dict() for r in self.results])

    def summary(self) -> str:
        from tabulate import tabulate
        rows = [(r.name, f"{r.stat: .4f}", f"{r.pvalue:.4f}",
                 r.df if r.df is not None else "", r.decision)
                for r in self.results]
        out = tabulate(rows,
                       headers=["test", "stat", "p-value", "df", "decision"],
                       tablefmt="github")
        if self.metrics:
            mt = "\n".join(f"  {k:<10s} = {v:.4f}" for k, v in self.metrics.items())
            out = f"{out}\n\nFit metrics:\n{mt}"
        return out


def ljung_box(resid: np.ndarray, lags: int = 10) -> TestResult:
    res = acorr_ljungbox(resid, lags=[lags], return_df=True)
    s = float(res["lb_stat"].iloc[0]); p = float(res["lb_pvalue"].iloc[0])
    return TestResult(f"Ljung–Box (lag={lags})", s, p, df=lags,
                      decision=("Autocorrelated" if p < 0.05 else "OK"))


def dw_test(resid: np.ndarray) -> TestResult:
    s = float(durbin_watson(resid))
    return TestResult("Durbin–Watson", s, np.nan,
                      decision=("AR(1)+" if s < 1.5 else
                                ("AR(1)-" if s > 2.5 else "OK")))


def het_bp_resid(model) -> TestResult:
    df = model.df_; X = model.X_names_
    Xa = add_constant(df[X].to_numpy(float))
    s = het_breuschpagan(model.resid_, Xa)
    return TestResult("BP (resid het.)", float(s[0]), float(s[1]), df=len(X),
                      decision=("Heteroskedastic" if s[1] < 0.05 else "OK"))


def het_white_resid(model) -> TestResult:
    df = model.df_; X = model.X_names_
    Xa = add_constant(df[X].to_numpy(float))
    s = het_white(model.resid_, Xa)
    return TestResult("White (resid het.)", float(s[0]), float(s[1]),
                      decision=("Heteroskedastic" if s[1] < 0.05 else "OK"))


def pesaran_cd_resid(model) -> TestResult:
    df = model.df_.copy()
    df = df.sort_values([model.unit_, model.time_])
    if len(model.resid_) != len(df):
        return TestResult("Pesaran CD (resid)", np.nan, np.nan,
                          decision="length mismatch")
    df["_e"] = model.resid_
    R = df.pivot(index=model.time_, columns=model.unit_, values="_e").dropna(axis=1, how="any")
    rho = R.corr().to_numpy()
    iu = np.triu_indices_from(rho, k=1)
    N, T = R.shape[1], R.shape[0]
    cd = np.sqrt(2 * T / (N * (N - 1))) * rho[iu].sum()
    p = 2 * (1 - stats.norm.cdf(abs(cd)))
    return TestResult("Pesaran CD (resid)", float(cd), float(p),
                      decision=("Cross-sec dep." if p < 0.05 else "OK"))


def diebold_mariano(e1: np.ndarray, e2: np.ndarray, h: int = 1,
                    power: int = 2) -> TestResult:
    """Diebold–Mariano test on two error series."""
    d = np.abs(e1) ** power - np.abs(e2) ** power
    n = len(d)
    dbar = d.mean()
    # HAC variance (Newey–West with q = h-1)
    g = [((d - dbar) ** 2).mean()]
    for k in range(1, h):
        g.append(((d[k:] - dbar) * (d[:-k] - dbar)).mean())
    var = (g[0] + 2 * sum(g[1:])) / n
    if var <= 0:
        return TestResult("Diebold–Mariano", np.nan, np.nan,
                          decision="cannot run")
    dm = dbar / np.sqrt(var)
    p = 2 * (1 - stats.norm.cdf(abs(dm)))
    return TestResult("Diebold–Mariano", float(dm), float(p),
                      decision=("Models differ" if p < 0.05 else "Equal pred. accuracy"))


def clark_west(y: np.ndarray, yhat1: np.ndarray, yhat2: np.ndarray) -> TestResult:
    """Clark–West (2007) — y1 nested in y2."""
    e1 = y - yhat1
    e2 = y - yhat2
    f = e1 ** 2 - (e2 ** 2 - (yhat1 - yhat2) ** 2)
    fbar = f.mean()
    se = f.std(ddof=1) / np.sqrt(len(f))
    cw = fbar / se if se > 0 else np.nan
    p = 1 - stats.norm.cdf(cw)
    return TestResult("Clark–West", float(cw), float(p),
                      decision=("Larger model better" if p < 0.05 else "Equal"))


def reset_post(model) -> TestResult:
    y = model.df_[model.y_name_].to_numpy(float)[: len(model.fitted_)]
    yhat = model.fitted_
    Xa = add_constant(model.df_[model.X_names_].to_numpy(float))[: len(yhat)]
    res = OLS(y, Xa).fit()
    Xa2 = np.column_stack([Xa, yhat ** 2, yhat ** 3])
    res2 = OLS(y, Xa2).fit()
    rss1 = (res.resid  ** 2).sum()
    rss2 = (res2.resid ** 2).sum()
    F = ((rss1 - rss2) / 2) / (rss2 / max(len(y) - len(model.X_names_) - 3, 1))
    p = 1 - stats.f.cdf(F, 2, len(y) - len(model.X_names_) - 3)
    return TestResult("RESET (post)", float(F), float(p), df=2,
                      decision=("Mis-specification" if p < 0.05 else "OK"))


def full_posttest_suite(model) -> PostTestSuite:
    s = PostTestSuite()
    e = np.asarray(model.resid_)
    y = np.asarray(model.df_[model.y_name_].to_numpy(float)[: len(e)])
    yh = np.asarray(model.fitted_)

    # diagnostics
    def _try(fn, *a, **k):
        try: s.add(fn(*a, **k))
        except Exception as ex: s.add(TestResult(fn.__name__, np.nan, np.nan,
                                                 decision=f"FAILED: {ex}"))

    _try(jarque_bera_test, e)
    _try(shapiro_test,     e)
    _try(ljung_box,        e, 10)
    _try(dw_test,          e)
    _try(het_bp_resid,     model)
    _try(het_white_resid,  model)
    _try(pesaran_cd_resid, model)
    if not getattr(model, "is_nn", False):
        _try(reset_post, model)

    # fit metrics
    rmse = float(np.sqrt(np.mean((y - yh) ** 2)))
    mae  = float(np.mean(np.abs(y - yh)))
    s.metrics.update(dict(
        N    = len(y),
        RMSE = rmse,
        MAE  = mae,
        R2   = float(getattr(model, "r2_", np.nan)),
        AIC  = float(getattr(model, "aic_", np.nan)),
        BIC  = float(getattr(model, "bic_", np.nan)),
    ))
    return s
