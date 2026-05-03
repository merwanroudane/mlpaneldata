"""mlpaneldata — Hybrid ML / econometric panel-data library.

Author : Dr Merwan Roudane <merwanroudane920@gmail.com>
GitHub : https://github.com/merwanroudane/mlpaneldata
"""
from .data        import simulate_panel, balance_panel, panel_describe, lag_panel
from .models      import (
    PooledOLS, FixedEffects, RandomEffects, Mundlak, FirstDifferences,
    PersistentChangeFilter, INNPanel, DNNPanel, HybridPanel,
)
from .tests       import full_pretest_suite, full_posttest_suite
from .diagnostics import (
    partial_derivatives, marginal_effects, permutation_importance,
    gradient_importance,
)
from .plots       import (
    plot_residuals, plot_qq, plot_pdp, plot_persistent_filter,
    plot_training_history, plot_partial_derivatives,
    plot_coefficient_stability, plot_heterogeneity,
    plot_forecast, diagnostic_dashboard,
)
from .tables      import regression_table, diagnostic_table, summary_table
from .reports     import Report

__author__  = "Dr Merwan Roudane"
__email__   = "merwanroudane920@gmail.com"
__url__     = "https://github.com/merwanroudane/mlpaneldata"
__version__ = "0.1.0"

__all__ = [
    "simulate_panel", "balance_panel", "panel_describe", "lag_panel",
    "PooledOLS", "FixedEffects", "RandomEffects", "Mundlak", "FirstDifferences",
    "PersistentChangeFilter", "INNPanel", "DNNPanel", "HybridPanel",
    "full_pretest_suite", "full_posttest_suite",
    "partial_derivatives", "marginal_effects",
    "permutation_importance", "gradient_importance",
    "plot_residuals", "plot_qq", "plot_pdp", "plot_persistent_filter",
    "plot_training_history", "plot_partial_derivatives",
    "plot_coefficient_stability", "plot_heterogeneity",
    "plot_forecast", "diagnostic_dashboard",
    "regression_table", "diagnostic_table", "summary_table",
    "Report",
]
