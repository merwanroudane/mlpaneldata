"""
Part 06: Deep Neural Network Panel Model (Paper 2 — Chronopoulos et al., 2023)
"""

cells = []

cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "---\n",
        "# 7. Deep NN Panel Estimator (Chronopoulos et al., 2023)\n",
        "---\n",
        "\n",
        "The Deep NN Panel model decomposes the relationship into:\n",
        "\n",
        "$$y_{it} = h(x_{it}; \\theta) + h_i(x_{it}; \\theta_i) + \\varepsilon_{it}$$\n",
        "\n",
        "where:\n",
        "- $h(\\cdot)$ is the **common** network (shared across all units)\n",
        "- $h_i(\\cdot)$ is the **idiosyncratic** per-unit head\n",
        "- This is the non-linear analogue of the heterogeneous panel model\n",
        "\n",
        "**Reference:** Chronopoulos, I., Chrysikou, K., Kapetanios, G., Mitchell, J. & Raftapostolos, A. (2023). *Deep Neural Network Estimation in Panel Data Models.* arXiv:2305.19921."
    ]
})

cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── 7.1 DNN Panel — Common + Idiosyncratic ──\n",
        "m_dnn = DNNPanel(\n",
        "    hidden=(32, 32),          # two hidden layers\n",
        "    idiosyncratic=True,       # per-unit head (paper specification)\n",
        "    lambda_idio=1e-3,         # ridge on idiosyncratic weights\n",
        "    epochs=150,\n",
        "    lr=1e-3,\n",
        "    batch_size=128,\n",
        "    demean_y=True,            # E(y_i) = 0 as in the paper\n",
        "    device='cpu',\n",
        "    verbose=False,\n",
        ")\n",
        "m_dnn.fit(df, y='y', X=X_vars, unit='unit', time='time')\n",
        "\n",
        "print('╔' + '═' * 60 + '╗')\n",
        "print('║' + ' MODEL 6: DEEP NN PANEL (Chronopoulos et al.)'.center(60) + '║')\n",
        "print('╚' + '═' * 60 + '╝')\n",
        "print(m_dnn.summary())\n",
    ]
})

cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── DNN Post-estimation tests ──\n",
        "post_dnn = full_posttest_suite(m_dnn)\n",
        "print('\\n📊 Post-Estimation Tests — DNN Panel')\n",
        "print(post_dnn.summary())\n",
    ]
})

cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── Training loss curve ──\n",
        "fig = plot_training_history(m_dnn)\n",
        "plt.show()\n",
    ]
})

cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── Diagnostic dashboard — DNN ──\n",
        "fig = diagnostic_dashboard(m_dnn)\n",
        "plt.show()\n",
    ]
})

cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── Partial Dependence Plot for Investment (x1) ──\n",
        "fig = plot_pdp(m_dnn, 'x1', df)\n",
        "plt.show()\n",
    ]
})

cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── Partial Dependence Plot for Trade (x2) ──\n",
        "fig = plot_pdp(m_dnn, 'x2', df)\n",
        "plt.show()\n",
    ]
})

cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── Partial Dependence Plot for Inflation (x5) ──\n",
        "fig = plot_pdp(m_dnn, 'x5', df)\n",
        "plt.show()\n",
    ]
})

cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── Partial derivatives over time (semi-structural analysis) ──\n",
        "fig = plot_partial_derivatives(m_dnn)\n",
        "plt.show()\n",
    ]
})

cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── Permutation importance ──\n",
        "perm_imp = permutation_importance(m_dnn, n_repeats=3)\n",
        "print('\\n📊 Permutation Importance — DNN Panel')\n",
        "print(perm_imp.to_string())\n",
        "\n",
        "fig = plot_importance(perm_imp, title='Permutation Importance — DNN Panel')\n",
        "plt.show()\n",
    ]
})

cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── Gradient × Input importance ──\n",
        "grad_imp = gradient_importance(m_dnn)\n",
        "print('\\n📊 Gradient × Input Importance — DNN Panel')\n",
        "print(grad_imp.to_string())\n",
        "\n",
        "fig = plot_importance(grad_imp, title='Gradient × Input Importance — DNN Panel')\n",
        "plt.show()\n",
    ]
})

cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── Marginal effects ──\n",
        "me = marginal_effects(m_dnn)\n",
        "print('\\n📊 Marginal Effects — DNN Panel')\n",
        "print('(Average ∂ŷ/∂x across observations)\\n')\n",
        "print(me.head(10).to_string())\n",
    ]
})

cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── Heterogeneity — Fitted vs Actual by country ──\n",
        "fig = plot_heterogeneity(m_dnn, top_n=12)\n",
        "plt.show()\n",
    ]
})
