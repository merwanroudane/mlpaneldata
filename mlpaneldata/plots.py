"""All plotting utilities."""
from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from typing import Optional, Sequence, Union, List
import torch

sns.set_theme(style="whitegrid", context="talk")
plt.rcParams.update({
    "figure.dpi"  : 110,
    "savefig.dpi" : 200,
    "axes.spines.top"  : False,
    "axes.spines.right": False,
})


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _save(fig, save: Optional[str]):
    if save is not None:
        fig.tight_layout()
        fig.savefig(save, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------
# Residual diagnostic plots
# ---------------------------------------------------------------------------
def plot_residuals(model, save: Optional[str] = None):
    """Residuals vs fitted, residual histogram, scale-location, leverage proxy."""
    fig, ax = plt.subplots(2, 2, figsize=(11, 9))
    e  = np.asarray(model.resid_)
    yh = np.asarray(model.fitted_)

    ax[0, 0].scatter(yh, e, s=12, alpha=0.5)
    ax[0, 0].axhline(0, color="red", lw=1)
    ax[0, 0].set(title="Residuals vs Fitted",
                 xlabel="Fitted", ylabel="Residual")

    sns.histplot(e, kde=True, ax=ax[0, 1], color="steelblue")
    ax[0, 1].set(title="Residual distribution", xlabel="Residual")

    ax[1, 0].scatter(yh, np.sqrt(np.abs(e)), s=12, alpha=0.5)
    ax[1, 0].set(title="Scale–Location",
                 xlabel="Fitted", ylabel=r"$\sqrt{|e|}$")

    ax[1, 1].plot(np.arange(len(e)), e, lw=0.7)
    ax[1, 1].axhline(0, color="red", lw=1)
    ax[1, 1].set(title="Residual sequence", xlabel="obs", ylabel="resid")
    return _save(fig, save)


def plot_qq(model, save: Optional[str] = None):
    fig, ax = plt.subplots(figsize=(6, 6))
    e = np.asarray(model.resid_)
    stats.probplot(e, dist="norm", plot=ax)
    ax.set_title("Normal Q-Q plot of residuals")
    return _save(fig, save)


# ---------------------------------------------------------------------------
# Partial dependence / ICE
# ---------------------------------------------------------------------------
def plot_pdp(model, feature: str, df: Optional[pd.DataFrame] = None,
             grid: int = 30, save: Optional[str] = None,
             ice_sample: int = 30):
    """Partial-dependence plot with optional ICE curves."""
    if df is None:
        df = model.df_
    g = np.linspace(df[feature].quantile(0.02),
                    df[feature].quantile(0.98), grid)
    pdp = np.zeros(grid)
    rng = np.random.default_rng(0)
    sample_idx = rng.choice(len(df), size=min(ice_sample, len(df)), replace=False)
    ice = np.zeros((len(sample_idx), grid))
    for j, v in enumerate(g):
        d = df.copy()
        d[feature] = v
        yhat = model.predict(d)
        # account for length differences (INN drops some obs)
        m = min(len(yhat), len(d))
        pdp[j] = np.mean(yhat[-m:])
        # ICE on sample
        for s, i in enumerate(sample_idx):
            ds = df.iloc[[i]].copy()
            ds[feature] = v
            yh = model.predict(ds)
            ice[s, j] = np.mean(yh[-1:])
    fig, ax = plt.subplots(figsize=(8, 5))
    for s in range(len(sample_idx)):
        ax.plot(g, ice[s], color="grey", lw=0.6, alpha=0.5)
    ax.plot(g, pdp, color="crimson", lw=2.5, label="PDP (mean)")
    ax.set(title=f"Partial dependence — {feature}",
           xlabel=feature, ylabel="E[y | x]")
    ax.legend()
    return _save(fig, save)


# ---------------------------------------------------------------------------
# Persistent change filter visualization (paper 1)
# ---------------------------------------------------------------------------
def plot_persistent_filter(filter_or_model, x: Optional[np.ndarray] = None,
                           ks: Sequence[float] = (1.0, 0.75, 0.5, 0.25),
                           save: Optional[str] = None):
    """Reproduce Figure 2 of the paper across a range of k values."""
    from .models.filters import PersistentChangeFilter

    if x is None:
        T = 1000
        # square-wave style sequence with a switch at t = T/2
        t0 = T // 2
        x = np.r_[np.zeros(T - t0), np.ones(t0)]
    x = np.asarray(x, dtype=float)

    fig, ax = plt.subplots(figsize=(8, 5))
    for k in ks:
        pcf = PersistentChangeFilter(init_k=k)
        with torch.no_grad():
            tr = pcf.trace(torch.tensor(x[None, :], dtype=torch.float32))
        ax.plot(np.arange(len(x)), tr[0].numpy(), label=f"k={k:g}")
    ax.plot(np.arange(len(x)), np.cumsum(x), "--", color="black", alpha=0.4,
            label="45° (cum-sum)")
    ax.set(title="Persistent Change Filter — D({x}) trajectories",
           xlabel="time", ylabel="D = p − q")
    ax.legend()
    return _save(fig, save)


# ---------------------------------------------------------------------------
# Training history
# ---------------------------------------------------------------------------
def plot_training_history(model, save: Optional[str] = None):
    if not hasattr(model, "history_") or not model.history_:
        raise ValueError("model has no training history")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(model.history_, lw=1.5)
    ax.set(title=f"Training loss — {getattr(model, 'name', model.__class__.__name__)}",
           xlabel="epoch", ylabel="loss")
    return _save(fig, save)


# ---------------------------------------------------------------------------
# Partial derivatives time profile (paper 2)
# ---------------------------------------------------------------------------
def plot_partial_derivatives(model, features: Optional[Sequence[str]] = None,
                             save: Optional[str] = None):
    """Plot the time profile of partial derivatives — semi-structural analysis."""
    from .diagnostics import partial_derivatives
    pd_df = partial_derivatives(model)
    df = model.df_.loc[pd_df.index]
    pd_df[model.time_] = df[model.time_].values
    feats = features or model.X_names_
    fig, ax = plt.subplots(figsize=(10, 5))
    for c in feats:
        s = pd_df.groupby(model.time_)[c].mean()
        ax.plot(s.index, s.values, label=c, lw=1.6)
    ax.axhline(0, color="black", lw=0.8)
    ax.set(title="Average partial derivative over time",
           xlabel=model.time_, ylabel=r"$\partial \hat y / \partial x_k$")
    ax.legend(loc="best", ncol=2, fontsize=9)
    return _save(fig, save)


# ---------------------------------------------------------------------------
# Coefficient stability across units / sub-samples
# ---------------------------------------------------------------------------
def plot_coefficient_stability(df: pd.DataFrame, y: str, X: Sequence[str],
                               unit: str = "unit", time: str = "time",
                               estimator: str = "pooled",
                               save: Optional[str] = None):
    """Run the chosen estimator unit-by-unit and plot coefficient histograms."""
    from .models.linear import PooledOLS
    rows = []
    for u, g in df.groupby(unit):
        if len(g) <= len(X) + 1:
            continue
        try:
            m = PooledOLS().fit(g, y=y, X=X, unit=unit, time=time)
            rows.append(m.params_.rename(u))
        except Exception:
            pass
    R = pd.concat(rows, axis=1).T
    fig, ax = plt.subplots(figsize=(10, 5))
    R.boxplot(ax=ax)
    ax.axhline(0, color="red", lw=0.8)
    ax.set(title="Coefficient stability across units",
           ylabel="coefficient")
    return _save(fig, save)


# ---------------------------------------------------------------------------
# Heterogeneity by unit
# ---------------------------------------------------------------------------
def plot_heterogeneity(model, top_n: int = 12, save: Optional[str] = None):
    """Plot fitted vs actual for the most-improved units (or first few)."""
    df = model.df_.copy()
    df = df.sort_values([model.unit_, model.time_])
    n = len(model.fitted_)
    df = df.iloc[-n:]
    df["_yhat"] = model.fitted_
    units = df[model.unit_].unique()[:top_n]
    cols = 3; rows = int(np.ceil(len(units) / cols))
    fig, ax = plt.subplots(rows, cols, figsize=(cols * 3.5, rows * 2.6),
                           sharex=False)
    ax = np.atleast_2d(ax).ravel()
    for i, u in enumerate(units):
        s = df[df[model.unit_] == u]
        ax[i].plot(s[model.time_], s[model.y_name_], "o-", ms=3, label="y")
        ax[i].plot(s[model.time_], s["_yhat"], "-", lw=1.5, label="ŷ")
        ax[i].set_title(f"unit={u}", fontsize=9)
    for j in range(len(units), len(ax)):
        ax[j].axis("off")
    handles, labels = ax[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", fontsize=9)
    fig.suptitle("Heterogeneity by unit", y=1.02)
    return _save(fig, save)


# ---------------------------------------------------------------------------
# Forecast plot
# ---------------------------------------------------------------------------
def plot_forecast(model, df_test: pd.DataFrame, save: Optional[str] = None):
    yhat = model.predict(df_test)
    n = min(len(yhat), len(df_test))
    df_test = df_test.sort_values([model.unit_, model.time_]).iloc[-n:].copy()
    df_test["_yhat"] = yhat[-n:]
    fig, ax = plt.subplots(figsize=(10, 5))
    for u in df_test[model.unit_].unique()[:8]:
        s = df_test[df_test[model.unit_] == u]
        ax.plot(s[model.time_], s[model.y_name_], "o-", ms=3, alpha=0.7,
                label=f"obs u={u}")
        ax.plot(s[model.time_], s["_yhat"], "--", lw=1.4)
    ax.set(title="Out-of-sample forecast", xlabel="time", ylabel=model.y_name_)
    ax.legend(loc="best", fontsize=8, ncol=2)
    return _save(fig, save)


# ---------------------------------------------------------------------------
# Feature importance bar chart
# ---------------------------------------------------------------------------
def plot_importance(importance: pd.Series, save: Optional[str] = None,
                    title: str = "Feature importance"):
    fig, ax = plt.subplots(figsize=(7, max(3, 0.3 * len(importance))))
    importance.sort_values().plot.barh(ax=ax, color="steelblue")
    ax.set(title=title, xlabel="importance")
    return _save(fig, save)


# ---------------------------------------------------------------------------
# Comprehensive dashboard
# ---------------------------------------------------------------------------
def diagnostic_dashboard(model, save: Optional[str] = None):
    """Single dashboard combining the most useful diagnostic plots."""
    fig = plt.figure(figsize=(15, 11))
    gs = fig.add_gridspec(3, 3, hspace=0.45, wspace=0.35)

    e  = np.asarray(model.resid_)
    yh = np.asarray(model.fitted_)
    y  = model.df_[model.y_name_].to_numpy(float)[: len(yh)]

    a = fig.add_subplot(gs[0, 0])
    a.scatter(yh, e, s=10, alpha=0.5); a.axhline(0, color="r", lw=1)
    a.set(title="Residuals vs Fitted", xlabel="fitted", ylabel="resid")

    a = fig.add_subplot(gs[0, 1])
    sns.histplot(e, kde=True, ax=a, color="steelblue")
    a.set(title="Residual distribution")

    a = fig.add_subplot(gs[0, 2])
    stats.probplot(e, dist="norm", plot=a); a.set_title("Q-Q plot")

    a = fig.add_subplot(gs[1, 0])
    a.scatter(y, yh, s=10, alpha=0.5)
    lo, hi = float(min(y.min(), yh.min())), float(max(y.max(), yh.max()))
    a.plot([lo, hi], [lo, hi], "r--", lw=1)
    a.set(title="Actual vs Fitted", xlabel="y", ylabel="ŷ")

    a = fig.add_subplot(gs[1, 1])
    a.plot(np.arange(len(e)), e, lw=0.6); a.axhline(0, color="r", lw=1)
    a.set(title="Residual sequence")

    a = fig.add_subplot(gs[1, 2])
    pd.Series(e).rolling(30, min_periods=5).std().plot(ax=a)
    a.set(title="Rolling residual SD (window=30)")

    a = fig.add_subplot(gs[2, 0])
    if hasattr(model, "history_") and model.history_:
        a.plot(model.history_); a.set(title="Training loss", xlabel="epoch")
    else:
        a.bar(range(len(model.params_)), np.abs(model.params_.values))
        a.set_xticks(range(len(model.params_)))
        a.set_xticklabels(model.params_.index, rotation=45, ha="right",
                          fontsize=7)
        a.set(title="|coefficients|")

    a = fig.add_subplot(gs[2, 1])
    df_e = model.df_.copy()
    df_e = df_e.sort_values([model.unit_, model.time_]).iloc[-len(e):]
    df_e["_e"] = e
    by = df_e.groupby(model.unit_)["_e"].mean()
    by.plot(kind="bar", ax=a)
    a.axhline(0, color="r", lw=1)
    a.set(title="Mean residual per unit", xlabel="")
    a.tick_params(axis="x", rotation=90, labelsize=6)

    a = fig.add_subplot(gs[2, 2])
    by_t = df_e.groupby(model.time_)["_e"].mean()
    by_t.plot(ax=a)
    a.axhline(0, color="r", lw=1)
    a.set(title="Mean residual per period", xlabel=model.time_)

    fig.suptitle(f"Diagnostics — {getattr(model, 'name', model.__class__.__name__)}",
                 y=1.00, fontsize=14, weight="bold")
    return _save(fig, save)
