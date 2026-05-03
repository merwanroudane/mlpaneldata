"""Pretty publication-quality tables.

* ``regression_table`` — side-by-side coefficient table for several
  fitted models (Pooled / FE / RE / Mundlak / FD / Hybrid).
* ``diagnostic_table`` — pre/post test results in one block.
* ``summary_table``    — fit statistics across models.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from typing import Sequence, Union, Optional
from tabulate import tabulate


# ---------------------------------------------------------------------------
def _stars(p: float) -> str:
    if np.isnan(p): return ""
    if p < 0.01: return "***"
    if p < 0.05: return "**"
    if p < 0.10: return "*"
    return ""


def regression_table(models: Sequence, model_names: Optional[Sequence[str]] = None,
                     digits: int = 3, fmt: str = "github") -> str:
    """Side-by-side regression table."""
    if model_names is None:
        model_names = [getattr(m, "name", m.__class__.__name__) for m in models]
    var_set: list = []
    for m in models:
        for v in m.params_.index:
            if v not in var_set:
                var_set.append(v)

    table = []
    for v in var_set:
        row = [v]
        for m in models:
            if v in m.params_.index:
                b  = m.params_[v]
                se = m.bse_[v] if (hasattr(m, "bse_") and m.bse_ is not None
                                   and v in m.bse_.index) else np.nan
                p  = m.pvalues_[v] if (hasattr(m, "pvalues_") and m.pvalues_ is not None
                                       and v in m.pvalues_.index) else np.nan
                cell = f"{b:.{digits}f}{_stars(p)}"
                if not np.isnan(se):
                    cell += f"\n({se:.{digits}f})"
                row.append(cell)
            else:
                row.append("—")
        table.append(row)

    # footer with fit stats
    footer_keys = [("N",     lambda m: getattr(m, "n_obs_", "")),
                   ("k",     lambda m: getattr(m, "k_",     "")),
                   ("R2",    lambda m: getattr(m, "r2_",    np.nan)),
                   ("adjR2", lambda m: getattr(m, "adj_r2_",np.nan)),
                   ("AIC",   lambda m: getattr(m, "aic_",   np.nan)),
                   ("BIC",   lambda m: getattr(m, "bic_",   np.nan))]
    for k, fn in footer_keys:
        row = [k] + [_format_stat(fn(m), digits) for m in models]
        table.append(row)

    return tabulate(table, headers=[""] + list(model_names), tablefmt=fmt)


def _format_stat(v, d):
    if isinstance(v, float):
        if np.isnan(v): return ""
        return f"{v:.{d}f}"
    return str(v)


def diagnostic_table(suite, fmt: str = "github") -> str:
    """Format a (pre or post) test suite into a markdown table."""
    return suite.summary()


def summary_table(models: Sequence, model_names: Optional[Sequence[str]] = None,
                  digits: int = 3, fmt: str = "github") -> str:
    """One-row-per-model fit summary."""
    if model_names is None:
        model_names = [getattr(m, "name", m.__class__.__name__) for m in models]
    rows = []
    for m, n in zip(models, model_names):
        rows.append({
            "model": n,
            "N":     getattr(m, "n_obs_", ""),
            "k":     getattr(m, "k_", ""),
            "R2":    getattr(m, "r2_", np.nan),
            "adjR2": getattr(m, "adj_r2_", np.nan),
            "AIC":   getattr(m, "aic_", np.nan),
            "BIC":   getattr(m, "bic_", np.nan),
        })
    df = pd.DataFrame(rows)
    return tabulate(df, headers="keys", tablefmt=fmt, showindex=False,
                    floatfmt=f".{digits}f")
