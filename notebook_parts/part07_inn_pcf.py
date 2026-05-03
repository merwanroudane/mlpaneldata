"""
Part 07: Interpretable Neural Network with Persistent Change Filter (Paper 1)
"""

cells = []

cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "---\n",
        "# 8. Interpretable Neural Network — INN (Yang, Zheng & E, 2020)\n",
        "---\n",
        "\n",
        "The INN architecture follows four interpretable layers:\n",
        "\n",
        "$$g(x; \\theta) = g^{(4)} \\circ g^{(3)} \\circ g^{(2)} \\circ g^{(1)}(x)$$\n",
        "\n",
        "| Layer | Function | Purpose |\n",
        "|-------|----------|--------|\n",
        "| $g^{(1)}$ | Sigmoid splitting | Decision-tree-like feature selection |\n",
        "| $g^{(2)}$ | Linear reduction | Sparse dimension reduction (bottleneck) |\n",
        "| $g^{(3)}$ | Persistent Change Filter | Captures duration of persistent jumps |\n",
        "| $g^{(4)}$ | L1-penalized head | Variable selection via Lasso |\n",
        "\n",
        "### The Persistent Change Filter\n",
        "\n",
        "$$p_1 = x_1, \\quad p_{t+1} = [1 + k(x_{t+1} - 1)] \\cdot p_t + x_{t+1}$$\n",
        "$$q_1 = 1-x_1, \\quad q_{t+1} = [1 + k(-x_{t+1})] \\cdot q_t + (1 - x_{t+1})$$\n",
        "$$D = p_T - q_T$$\n",
        "\n",
        "**Reference:** Yang, Y., Zheng, Z. & E, W. (2020). *Interpretable Neural Networks for Panel Data Analysis in Economics.* arXiv:2010.05311."
    ]
})

cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── 8.1 Persistent Change Filter — Visualization ──\n",
        "# Reproduces Figure 2 of Yang–Zheng–E (2020)\n",
        "\n",
        "fig = plot_persistent_filter(None, ks=(1.0, 0.75, 0.5, 0.25, 0.1))\n",
        "fig.suptitle('Persistent Change Filter — D({x}) Trajectories\\n(Figure 2 of Yang–Zheng–E, 2020)',\n",
        "             fontsize=12, fontweight='bold', y=1.04)\n",
        "plt.show()\n",
    ]
})

cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── 8.2 Custom PCF demo with different input signals ──\n",
        "from mlpaneldata.models.filters import PersistentChangeFilter\n",
        "\n",
        "fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))\n",
        "\n",
        "# Signal 1: Step function\n",
        "T = 200\n",
        "x_step = np.concatenate([np.zeros(100), np.ones(100)])\n",
        "# Signal 2: Gradual ramp\n",
        "x_ramp = np.linspace(0, 1, T)\n",
        "# Signal 3: Oscillating\n",
        "x_osc = 0.5 + 0.4 * np.sin(np.linspace(0, 4 * np.pi, T))\n",
        "\n",
        "for ax, x, title in zip(axes, [x_step, x_ramp, x_osc],\n",
        "                         ['Step Function', 'Gradual Ramp', 'Oscillating']):\n",
        "    pcf = PersistentChangeFilter(init_k=0.5)\n",
        "    with torch.no_grad():\n",
        "        tr = pcf.trace(torch.tensor(x[None, :], dtype=torch.float32))\n",
        "    ax.plot(x, 'b-', alpha=0.4, label='Input x(t)')\n",
        "    ax.plot(tr[0].numpy(), 'r-', lw=2, label='PCF D(t)')\n",
        "    ax.set_title(title, fontweight='bold')\n",
        "    ax.legend(fontsize=8)\n",
        "fig.suptitle('Persistent Change Filter on Different Input Signals', fontweight='bold', y=1.02)\n",
        "fig.tight_layout()\n",
        "plt.show()\n",
    ]
})

cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── 8.3 INN Panel — Regression task on our macro panel ──\n",
        "m_inn = INNPanel(\n",
        "    lags=4,                   # s = 4 lagged periods\n",
        "    reduced_dim=6,            # bottleneck dimension R\n",
        "    task='regression',        # continuous outcome (GDP growth)\n",
        "    lambda_l1=1e-3,           # L1 penalty on head → variable selection\n",
        "    epochs=150,\n",
        "    lr=1e-2,\n",
        "    batch_size=128,\n",
        "    device='cpu',\n",
        "    verbose=False,\n",
        ")\n",
        "m_inn.fit(df, y='y', X=X_vars, unit='unit', time='time')\n",
        "\n",
        "print('╔' + '═' * 60 + '╗')\n",
        "print('║' + ' MODEL 7: INTERPRETABLE NN (Yang–Zheng–E)'.center(60) + '║')\n",
        "print('╚' + '═' * 60 + '╝')\n",
        "print(m_inn.summary())\n",
    ]
})

cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── Feature importance (interpretable features from L1 head) ──\n",
        "fi = m_inn.feature_importance()\n",
        "print('\\n📊 Interpretable Feature Importance (|head weight|)')\n",
        "print(fi.to_string())\n",
        "\n",
        "fig = plot_importance(fi, title='INN Feature Importance (|head weight|)')\n",
        "plt.show()\n",
    ]
})

cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── Learned k parameters of the PCF ──\n",
        "print('\\n📊 Learned k (Persistent Change Filter smoothing parameters)')\n",
        "print(m_inn.k_filter_.to_string())\n",
        "\n",
        "fig, ax = plt.subplots(figsize=(8, 4))\n",
        "m_inn.k_filter_.plot(kind='bar', ax=ax, color='steelblue')\n",
        "ax.set_title('Learned k Values — Persistent Change Filter', fontweight='bold')\n",
        "ax.set_ylabel('k ∈ [0, 1]')\n",
        "ax.set_ylim(0, 1)\n",
        "fig.tight_layout()\n",
        "plt.show()\n",
    ]
})

cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── INN Training loss ──\n",
        "fig = plot_training_history(m_inn)\n",
        "plt.show()\n",
    ]
})
