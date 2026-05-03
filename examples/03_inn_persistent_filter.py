"""Interpretable NN with Persistent Change Filter (Yang–Zheng–E, 2020)."""
from mlpaneldata.data       import simulate_panel
from mlpaneldata.models     import INNPanel
from mlpaneldata.plots      import (plot_persistent_filter, plot_training_history,
                                    plot_importance)

# Demo of the persistent change filter (Figure 2 of the paper).
plot_persistent_filter(None, save="pcf_demo.png")

# Simulated *binary* employment-style outcome.
df = simulate_panel(n_units=25, n_periods=30, n_features=5,
                    nonlinear=True, binary=True, seed=2)

m = INNPanel(lags=6, reduced_dim=8, task="binary",
             lambda_l1=1e-3, epochs=120, lr=1e-2, verbose=False)
m.fit(df, y="y", X=["x1","x2","x3","x4","x5"])

print(m.summary())
print("\nFeature (interpretable) importance:")
print(m.feature_importance())

plot_training_history(m, save="inn_train.png")
plot_importance(m.feature_importance(), save="inn_importance.png",
                title="Interpretable feature importance")
