"""Deep NN panel (Chronopoulos et al., 2023) on a non-linear DGP."""
from mlpaneldata.data        import simulate_panel
from mlpaneldata.models      import DNNPanel
from mlpaneldata.tests       import full_posttest_suite
from mlpaneldata.diagnostics import (partial_derivatives, marginal_effects,
                                     permutation_importance)
from mlpaneldata.plots       import (diagnostic_dashboard, plot_training_history,
                                     plot_partial_derivatives, plot_pdp)

df = simulate_panel(n_units=20, n_periods=30, n_features=5,
                    nonlinear=True, seed=1)

m = DNNPanel(hidden=(32, 32), idiosyncratic=True,
             lambda_idio=1e-3, epochs=200, lr=1e-3, verbose=False)
m.fit(df, y="y", X=["x1","x2","x3","x4","x5"])

print(m.summary())
print(full_posttest_suite(m).summary())

print("\nPermutation importance:")
print(permutation_importance(m, n_repeats=3))

print("\nMarginal effects (overall):")
print(marginal_effects(m).head())

diagnostic_dashboard(m,           save="dnn_dashboard.png")
plot_training_history(m,          save="dnn_train.png")
plot_partial_derivatives(m,       save="dnn_pd.png")
plot_pdp(m, "x1",                 save="dnn_pdp_x1.png")
