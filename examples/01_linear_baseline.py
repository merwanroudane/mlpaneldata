"""Linear-baseline example: pooled, FE, RE, Mundlak, FD with full pre-tests."""
from mlpaneldata.data    import simulate_panel
from mlpaneldata.models  import (PooledOLS, FixedEffects, RandomEffects,
                                 Mundlak, FirstDifferences)
from mlpaneldata.tests   import full_pretest_suite, full_posttest_suite
from mlpaneldata.tables  import regression_table, summary_table
from mlpaneldata.plots   import diagnostic_dashboard

df = simulate_panel(n_units=30, n_periods=40, n_features=5,
                    nonlinear=False, seed=0)

pre = full_pretest_suite(df, y="y", X=["x1","x2","x3","x4","x5"],
                         unit="unit", time="time")
print(pre.summary())

models = [
    PooledOLS().fit(df, y="y", X=["x1","x2","x3","x4","x5"]),
    FixedEffects().fit(df, y="y", X=["x1","x2","x3","x4","x5"]),
    RandomEffects().fit(df, y="y", X=["x1","x2","x3","x4","x5"]),
    Mundlak().fit(df, y="y", X=["x1","x2","x3","x4","x5"]),
    FirstDifferences().fit(df, y="y", X=["x1","x2","x3","x4","x5"]),
]

print("\n", regression_table(models))
print("\n", summary_table(models))

post = full_posttest_suite(models[1])     # post-tests for FE
print("\n", post.summary())
diagnostic_dashboard(models[1], save="dashboard_fe.png")
