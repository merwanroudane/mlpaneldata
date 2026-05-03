"""Hybrid linear + NN panel estimator with full pipeline + report."""
from mlpaneldata.data        import simulate_panel
from mlpaneldata.models      import (HybridPanel, FixedEffects, PooledOLS, DNNPanel)
from mlpaneldata.tests       import full_pretest_suite, full_posttest_suite
from mlpaneldata.tables      import regression_table, summary_table
from mlpaneldata.plots       import diagnostic_dashboard
from mlpaneldata.reports     import Report

df = simulate_panel(n_units=30, n_periods=40, n_features=5,
                    nonlinear=True, seed=42)

pre = full_pretest_suite(df, y="y", X=["x1","x2","x3","x4","x5"])
print(pre.summary())

linear = FixedEffects().fit(df, y="y", X=["x1","x2","x3","x4","x5"])
nn     = DNNPanel(hidden=(32,32), epochs=150).fit(
            df, y="y", X=["x1","x2","x3","x4","x5"])
hybrid = HybridPanel(linear_part="within",
                     nn_part="dnn_panel",
                     nn_kwargs=dict(hidden=(32,32), epochs=150)).fit(
            df, y="y", X=["x1","x2","x3","x4","x5"])

models = [linear, nn, hybrid]
print("\n", regression_table(models, model_names=["FE", "DNN", "Hybrid"]))
print("\n", summary_table(models, model_names=["FE", "DNN", "Hybrid"]))

# generate a Markdown report
rep = (Report("Hybrid panel-data analysis", outdir="report")
       .header()
       .pretests(df, "y", ["x1","x2","x3","x4","x5"])
       .models(models)
       .posttests(hybrid)
       .plots(hybrid)
       .persistent_filter_demo()
       )
print("\nReport generated at:", rep.render())
