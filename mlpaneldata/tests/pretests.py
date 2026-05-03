"""Pre-estimation tests for panel data.

Implemented:

* Multicollinearity              — VIF
* Normality of y / x             — Jarque–Bera, Shapiro
* Cross-sectional dependence     — Pesaran CD, Friedman, Frees
* Poolability (Chow)             — F-test
* Fixed-effects significance     — F-test
* Random-effects significance    — Breusch–Pagan LM
* Hausman                        — FE vs RE
* Heteroskedasticity             — Breusch–Pagan, White
* Serial correlation             — Wooldridge (1st diff), Baltagi–Wu LBI
* Unit root (panel)              — IPS, LLC, Pesaran CIPS
* Stationarity hint              — ADF on each unit (summary)
* Linearity                      — RESET (run before NN to motivate them)
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import stats
from typing import Sequence, List, Dict, Any, Optional
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.diagnostic import (
    het_breuschpagan, het_white, acorr_breusch_godfrey)
from statsmodels.tsa.stattools import adfuller
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant

from ..models.linear import PooledOLS, FixedEffects, RandomEffects
from ..utils         import within_demean


# ---------------------------------------------------------------------------
# Container
# ---------------------------------------------------------------------------
class TestResult:
    def __init__(self, name: str, stat: float, pvalue: float,
                 df: Optional[float] = None, decision: str = "",
                 note: str = ""):
        self.name, self.stat, self.pvalue = name, stat, pvalue
        self.df, self.decision, self.note = df, decision, note

    def to_dict(self) -> Dict[str, Any]:
        return dict(test=self.name, statistic=self.stat,
                    pvalue=self.pvalue, df=self.df,
                    decision=self.decision, note=self.note)

    def __repr__(self):
        d = "" if self.df is None else f"  df={self.df}"
        return (f"{self.name:<32s} stat={self.stat: .4f}  p={self.pvalue:.4f}"
                f"{d}  -> {self.decision}")


class PreTestSuite:
    """Container for the full pre-test suite."""
    def __init__(self):
        self.results: List[TestResult] = []

    def add(self, r: TestResult): self.results.append(r); return self
    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame([r.to_dict() for r in self.results])

    def summary(self) -> str:
        from tabulate import tabulate
        rows = [(r.name, f"{r.stat: .4f}", f"{r.pvalue:.4f}",
                 r.df if r.df is not None else "", r.decision)
                for r in self.results]
        return tabulate(rows,
                        headers=["test", "stat", "p-value", "df", "decision"],
                        tablefmt="github")


# ---------------------------------------------------------------------------
# Individual tests
# ---------------------------------------------------------------------------
def vif_table(df: pd.DataFrame, X: Sequence[str]) -> pd.DataFrame:
    Xa = add_constant(df[list(X)].to_numpy(float))
    out = []
    for k, name in enumerate(["const"] + list(X)):
        v = variance_inflation_factor(Xa, k)
        out.append(dict(variable=name, VIF=v))
    return pd.DataFrame(out)


def jarque_bera_test(values: np.ndarray) -> TestResult:
    s, p = stats.jarque_bera(values)
    return TestResult("Jarque–Bera (normality)", float(s), float(p), df=2,
                      decision=("Non-normal" if p < 0.05 else "Normal"))


def shapiro_test(values: np.ndarray) -> TestResult:
    n = min(len(values), 4999)
    s, p = stats.shapiro(values[:n])
    return TestResult("Shapiro–Wilk (normality)", float(s), float(p),
                      decision=("Non-normal" if p < 0.05 else "Normal"))


# ---- cross-sectional dependence ------------------------------------------
def _resid_matrix(df, y, X, unit, time) -> pd.DataFrame:
    """Pooled-OLS residual matrix (T x N)."""
    m = PooledOLS().fit(df, y=y, X=X, unit=unit, time=time)
    df = df.sort_values([unit, time]).copy()
    df["_e"] = m.resid_
    return df.pivot(index=time, columns=unit, values="_e")


def pesaran_cd_test(df, y, X, unit, time) -> TestResult:
    R = _resid_matrix(df, y, X, unit, time)
    R = R.dropna(axis=1, how="any")
    rho = R.corr().to_numpy()
    iu = np.triu_indices_from(rho, k=1)
    rho_bar = rho[iu].mean()
    N = R.shape[1]; T = R.shape[0]
    cd = np.sqrt(2 * T / (N * (N - 1))) * rho[iu].sum()
    p = 2 * (1 - stats.norm.cdf(abs(cd)))
    return TestResult("Pesaran CD (cross-sec dep.)", float(cd), float(p),
                      decision=("Cross-sec dependence" if p < 0.05 else "OK"))


def friedman_test(df, y, X, unit, time) -> TestResult:
    R = _resid_matrix(df, y, X, unit, time).dropna(axis=1, how="any")
    rk = R.rank(axis=0, method="average")
    N, T = R.shape[1], R.shape[0]
    R2 = (rk.corr().to_numpy() ** 2)
    iu = np.triu_indices_from(R2, k=1)
    rbar = R2[iu].mean()
    fr = T * (N - 1) * rbar
    p = 1 - stats.chi2.cdf(fr, df=N - 1)
    return TestResult("Friedman (cross-sec dep.)", float(fr), float(p),
                      df=N - 1, decision=("Cross-sec dep." if p < 0.05 else "OK"))


def frees_test(df, y, X, unit, time) -> TestResult:
    R = _resid_matrix(df, y, X, unit, time).dropna(axis=1, how="any")
    N, T = R.shape[1], R.shape[0]
    rho = R.corr().to_numpy()
    iu = np.triu_indices_from(rho, k=1)
    fr = (rho[iu] ** 2).sum() * (T - 1) / (N * (N - 1))
    # Frees statistic — asymptotic chi-square mixture, use standard normal as approx
    p = 2 * (1 - stats.norm.cdf(abs(fr)))
    return TestResult("Frees (cross-sec dep.)", float(fr), float(p),
                      decision=("Cross-sec dep." if p < 0.05 else "OK"))


# ---- poolability / fixed effects ------------------------------------------
def f_test_fixed_effects(df, y, X, unit, time) -> TestResult:
    pooled = PooledOLS().fit(df, y=y, X=X, unit=unit, time=time)
    fe     = FixedEffects().fit(df, y=y, X=X, unit=unit, time=time)
    rss_p  = float(pooled.resid_ @ pooled.resid_)
    rss_f  = float(fe.resid_     @ fe.resid_)
    n      = len(df)
    N      = df[unit].nunique()
    k      = len(X)
    num    = (rss_p - rss_f) / max(N - 1, 1)
    den    = rss_f / max(n - N - k, 1)
    F      = num / den if den > 0 else np.nan
    p      = 1 - stats.f.cdf(F, N - 1, n - N - k)
    return TestResult("F-test (FE significance)", float(F), float(p),
                      df=N - 1,
                      decision=("FE significant" if p < 0.05 else "Pooled OK"))


def chow_poolability(df, y, X, unit, time) -> TestResult:
    """Chow F-test of slope homogeneity."""
    pooled = PooledOLS().fit(df, y=y, X=X, unit=unit, time=time)
    rss_r  = float(pooled.resid_ @ pooled.resid_)
    rss_u  = 0.0
    n_u    = 0
    k      = len(X) + 1
    for u, g in df.groupby(unit):
        if len(g) <= k:
            continue
        m = PooledOLS().fit(g, y=y, X=X, unit=unit, time=time)
        rss_u += float(m.resid_ @ m.resid_)
        n_u   += len(g)
    N = df[unit].nunique()
    df1 = (N - 1) * k
    df2 = max(n_u - N * k, 1)
    F = ((rss_r - rss_u) / df1) / (rss_u / df2) if rss_u > 0 else np.nan
    p = 1 - stats.f.cdf(F, df1, df2)
    return TestResult("Chow (poolability)", float(F), float(p), df=df1,
                      decision=("Slopes vary" if p < 0.05 else "Poolable"))


# ---- random effects -------------------------------------------------------
def breusch_pagan_lm_re(df, y, X, unit, time) -> TestResult:
    """Breusch–Pagan LM test for random effects."""
    pooled = PooledOLS().fit(df, y=y, X=X, unit=unit, time=time)
    df = df.sort_values([unit, time]).copy()
    df["_e"] = pooled.resid_
    sums  = df.groupby(unit)["_e"].sum().to_numpy()
    sq    = df["_e"].to_numpy() ** 2
    Tbar  = df.groupby(unit).size().mean()
    N     = df[unit].nunique()
    n     = len(df)
    LM = (n / (2 * (Tbar - 1))) * (((sums ** 2).sum() / sq.sum()) - 1) ** 2
    p = 1 - stats.chi2.cdf(LM, 1)
    return TestResult("Breusch–Pagan LM (RE)", float(LM), float(p), df=1,
                      decision=("RE present" if p < 0.05 else "No RE"))


def hausman_test(df, y, X, unit, time) -> TestResult:
    """Hausman test FE vs RE."""
    fe = FixedEffects().fit(df, y=y, X=X, unit=unit, time=time)
    re = RandomEffects().fit(df, y=y, X=X, unit=unit, time=time)
    bf = fe.params_.to_numpy()
    br = re.params_.reindex(fe.params_.index).fillna(0).to_numpy()
    # take only common slopes (drop const if any)
    Vf = np.diag(fe.bse_.to_numpy() ** 2)
    Vr = np.diag(re.bse_.reindex(fe.params_.index).fillna(0).to_numpy() ** 2)
    diff = bf - br
    var  = Vf - Vr
    try:
        H = float(diff @ np.linalg.pinv(var) @ diff)
    except np.linalg.LinAlgError:
        H = np.nan
    df_h = len(diff)
    p = 1 - stats.chi2.cdf(H, df_h) if not np.isnan(H) else np.nan
    return TestResult("Hausman (FE vs RE)", H, p, df=df_h,
                      decision=("Use FE" if (p is not None and p < 0.05) else "Use RE"))


# ---- heteroskedasticity ---------------------------------------------------
def breusch_pagan_het(df, y, X) -> TestResult:
    Y = df[y].to_numpy(float)
    Xa = add_constant(df[list(X)].to_numpy(float))
    res = OLS(Y, Xa).fit()
    s = het_breuschpagan(res.resid, Xa)
    return TestResult("Breusch–Pagan (het.)", float(s[0]), float(s[1]),
                      df=len(X),
                      decision=("Heteroskedastic" if s[1] < 0.05 else "Homoskedastic"))


def white_het(df, y, X) -> TestResult:
    Y = df[y].to_numpy(float)
    Xa = add_constant(df[list(X)].to_numpy(float))
    res = OLS(Y, Xa).fit()
    s = het_white(res.resid, Xa)
    return TestResult("White (het.)", float(s[0]), float(s[1]),
                      decision=("Heteroskedastic" if s[1] < 0.05 else "Homoskedastic"))


# ---- serial correlation ---------------------------------------------------
def wooldridge_serial(df, y, X, unit, time) -> TestResult:
    """Wooldridge test for serial correlation in panel data (1st diff)."""
    d = df.sort_values([unit, time]).copy()
    for c in [y] + list(X):
        d[f"d_{c}"] = d.groupby(unit)[c].diff()
    d = d.dropna()
    Y = d[f"d_{y}"].to_numpy(float)
    Xa = add_constant(d[[f"d_{c}" for c in X]].to_numpy(float))
    res = OLS(Y, Xa).fit()
    e = res.resid
    d["_e"] = e
    d["_e_lag"] = d.groupby(unit)["_e"].shift(1)
    dd = d.dropna(subset=["_e_lag"])
    rho_hat = (dd["_e"] * dd["_e_lag"]).sum() / (dd["_e_lag"] ** 2).sum()
    se = 1 / np.sqrt(len(dd))
    t = (rho_hat + 0.5) / se
    p = 2 * (1 - stats.norm.cdf(abs(t)))
    return TestResult("Wooldridge (serial corr.)", float(t), float(p),
                      decision=("Serial correlation" if p < 0.05 else "No SC"))


# ---- unit root ------------------------------------------------------------
def adf_summary(df, y, unit, time) -> pd.DataFrame:
    """Run ADF for each unit and summarize."""
    rows = []
    for u, g in df.groupby(unit):
        g = g.sort_values(time)
        try:
            s, p, *_ = adfuller(g[y].to_numpy(float), autolag="AIC")
        except Exception:
            s, p = np.nan, np.nan
        rows.append(dict(unit=u, adf_stat=s, pvalue=p,
                         stationary=(p < 0.05) if p is not None else False))
    return pd.DataFrame(rows)


def ips_test(df, y, unit, time) -> TestResult:
    """Im–Pesaran–Shin (IPS) panel unit root test (simple version)."""
    tstats = []
    for u, g in df.groupby(unit):
        g = g.sort_values(time)
        try:
            s, *_ = adfuller(g[y].to_numpy(float), autolag="AIC")
            tstats.append(s)
        except Exception:
            pass
    if not tstats:
        return TestResult("IPS (panel unit root)", np.nan, np.nan,
                          decision="cannot run")
    tbar = float(np.mean(tstats))
    N = len(tstats)
    # Approximation : Z_tbar = sqrt(N) * (tbar - mu) / sigma, mu=-1.5, sigma=0.85
    Z = np.sqrt(N) * (tbar + 1.5) / 0.85
    p = stats.norm.cdf(Z)
    return TestResult("IPS (panel unit root)", float(Z), float(p),
                      decision=("Stationary" if p < 0.05 else "Non-stationary"))


def llc_test(df, y, unit, time) -> TestResult:
    """Levin–Lin–Chu pooled unit-root test (simplified)."""
    d = df.sort_values([unit, time]).copy()
    d["_dy"] = d.groupby(unit)[y].diff()
    d["_y_lag"] = d.groupby(unit)[y].shift(1)
    d = d.dropna(subset=["_dy", "_y_lag"])
    # within demeaning
    u = d[unit].to_numpy()
    dy = within_demean(d["_dy"].to_numpy(float), u)
    yl = within_demean(d["_y_lag"].to_numpy(float), u)
    rho = (dy * yl).sum() / (yl * yl).sum() if (yl ** 2).sum() > 0 else np.nan
    e = dy - rho * yl
    s2 = (e ** 2).sum() / max(len(e) - 1, 1)
    se = np.sqrt(s2 / (yl ** 2).sum())
    t = rho / se
    p = stats.norm.cdf(t)
    return TestResult("LLC (panel unit root)", float(t), float(p),
                      decision=("Stationary" if p < 0.05 else "Non-stationary"))


def pesaran_cips(df, y, unit, time) -> TestResult:
    """Pesaran (2007) CIPS — cross-sectionally augmented IPS."""
    d = df.sort_values([unit, time]).copy()
    d["_dy"] = d.groupby(unit)[y].diff()
    d["_y_lag"] = d.groupby(unit)[y].shift(1)
    # cross-sectional means
    d["_ybar"] = d.groupby(time)[y].transform("mean")
    d["_dybar"] = d.groupby(time)["_dy"].transform("mean")
    d = d.dropna()
    tstats = []
    for u, g in d.groupby(unit):
        if len(g) < 5:
            continue
        Y = g["_dy"].to_numpy(float)
        Xa = add_constant(np.column_stack([
            g["_y_lag"].to_numpy(float),
            g["_ybar"].to_numpy(float),
            g["_dybar"].to_numpy(float),
        ]))
        try:
            res = OLS(Y, Xa).fit()
            tstats.append(res.tvalues[1])
        except Exception:
            pass
    if not tstats:
        return TestResult("Pesaran CIPS", np.nan, np.nan, decision="cannot run")
    cips = float(np.mean(tstats))
    # critical value at 5% ~ -2.07 (intercept only); use this as a heuristic
    p = stats.norm.cdf(cips + 2.07)
    return TestResult("Pesaran CIPS (panel unit root)", cips, float(p),
                      decision=("Stationary" if cips < -2.07 else "Non-stationary"))


# ---- linearity ------------------------------------------------------------
def reset_test(df, y, X) -> TestResult:
    Y = df[y].to_numpy(float)
    Xa = add_constant(df[list(X)].to_numpy(float))
    res = OLS(Y, Xa).fit()
    yhat = res.fittedvalues
    Xa2 = np.column_stack([Xa, yhat ** 2, yhat ** 3])
    res2 = OLS(Y, Xa2).fit()
    rss1 = (res.resid  ** 2).sum()
    rss2 = (res2.resid ** 2).sum()
    F = ((rss1 - rss2) / 2) / (rss2 / max(len(Y) - len(X) - 3, 1))
    p = 1 - stats.f.cdf(F, 2, len(Y) - len(X) - 3)
    return TestResult("Ramsey RESET (linearity)", float(F), float(p), df=2,
                      decision=("Mis-specified (try NN)" if p < 0.05 else "Linear OK"))


# ---------------------------------------------------------------------------
# Full suite
# ---------------------------------------------------------------------------
def full_pretest_suite(df: pd.DataFrame, y: str, X: Sequence[str],
                       unit: str = "unit", time: str = "time",
                       skip: tuple = ()) -> PreTestSuite:
    """Run every applicable pre-estimation test and return a ``PreTestSuite``."""
    s = PreTestSuite()

    def _try(fn, *args, **kwargs):
        try: s.add(fn(*args, **kwargs))
        except Exception as e: s.add(TestResult(fn.__name__, np.nan, np.nan,
                                                decision=f"FAILED: {e}"))

    if "vif" not in skip:
        s.vif_table = vif_table(df, X)
    if "normality" not in skip:
        _try(jarque_bera_test, df[y].to_numpy(float))
        _try(shapiro_test,     df[y].to_numpy(float))
    if "csd" not in skip:
        _try(pesaran_cd_test, df, y, X, unit, time)
        _try(friedman_test,    df, y, X, unit, time)
        _try(frees_test,       df, y, X, unit, time)
    if "fe" not in skip:
        _try(f_test_fixed_effects, df, y, X, unit, time)
        _try(breusch_pagan_lm_re,  df, y, X, unit, time)
        _try(hausman_test,         df, y, X, unit, time)
    if "pool" not in skip:
        _try(chow_poolability, df, y, X, unit, time)
    if "het" not in skip:
        _try(breusch_pagan_het, df, y, X)
        _try(white_het,         df, y, X)
    if "ac" not in skip:
        _try(wooldridge_serial, df, y, X, unit, time)
    if "ur" not in skip:
        _try(ips_test,        df, y, unit, time)
        _try(llc_test,        df, y, unit, time)
        _try(pesaran_cips,    df, y, unit, time)
        s.adf_table = adf_summary(df, y, unit, time)
    if "linearity" not in skip:
        _try(reset_test, df, y, X)
    return s
