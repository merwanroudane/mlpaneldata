"""
Part 08: Hybrid Linear + NN Panel, Model Comparison & Report
"""

cells = []

cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "---\n",
        "# 9. Hybrid Linear + NN Panel Estimator\n",
        "---\n",
        "\n",
        "The hybrid model is a **semi-parametric** two-step estimator:\n",
        "\n",
        "1. **Step 1:** Fit a linear panel model (FE) → interpretable coefficients\n",
        "2. **Step 2:** Fit a DNN on the residuals → captures non-linearity\n",
        "\n",
        "$$\\hat{y} = X'\\hat{\\beta}_{\\text{linear}} + \\hat{f}_{\\text{NN}}(X, \\text{unit})$$\n",
        "\n",
        "This is analogous to a **partially linear** panel model."
    ]
})

cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── 9.1 Hybrid: Fixed Effects + DNN Panel ──\n",
        "m_hybrid = HybridPanel(\n",
        "    linear_part='within',                # FE for interpretable part\n",
        "    nn_part='dnn_panel',                  # DNN for non-linear residual\n",
        "    linear_kwargs=dict(entity_effects=True),\n",
        "    nn_kwargs=dict(hidden=(32, 32), epochs=150, lr=1e-3,\n",
        "                   idiosyncratic=True, lambda_idio=1e-3),\n",
        ")\n",
        "m_hybrid.fit(df, y='y', X=X_vars, unit='unit', time='time')\n",
        "\n",
        "print('╔' + '═' * 60 + '╗')\n",
        "print('║' + ' MODEL 8: HYBRID FE + DNN PANEL'.center(60) + '║')\n",
        "print('╚' + '═' * 60 + '╝')\n",
        "print(m_hybrid.summary())\n",
    ]
})

cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── Hybrid Post-tests ──\n",
        "post_hybrid = full_posttest_suite(m_hybrid)\n",
        "print('\\n📊 Post-Estimation Tests — Hybrid Model')\n",
        "print(post_hybrid.summary())\n",
    ]
})

cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── Hybrid diagnostic dashboard ──\n",
        "fig = diagnostic_dashboard(m_hybrid)\n",
        "plt.show()\n",
    ]
})

cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── Heterogeneity — Hybrid ──\n",
        "fig = plot_heterogeneity(m_hybrid, top_n=12)\n",
        "plt.show()\n",
    ]
})

cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── Partial derivatives — Hybrid (semi-structural) ──\n",
        "fig = plot_partial_derivatives(m_hybrid)\n",
        "plt.show()\n",
    ]
})

# ============================================================
# SECTION 10: FULL MODEL COMPARISON
# ============================================================
cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "---\n",
        "# 10. Diagnostics — Comprehensive Comparison\n",
        "---"
    ]
})

cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── Permutation importance comparison: FE vs DNN vs Hybrid ──\n",
        "fig, axes = plt.subplots(1, 3, figsize=(16, 5))\n",
        "for ax, m, name in zip(axes, [m_fe, m_dnn, m_hybrid],\n",
        "                        ['Fixed Effects', 'DNN Panel', 'Hybrid']):\n",
        "    try:\n",
        "        imp = permutation_importance(m, n_repeats=3)\n",
        "        imp.sort_values().plot.barh(ax=ax, color='steelblue')\n",
        "        ax.set_title(f'{name}', fontweight='bold', fontsize=10)\n",
        "        ax.set_xlabel('Permutation importance (ΔRMSE)')\n",
        "    except Exception as e:\n",
        "        ax.text(0.5, 0.5, f'Error: {e}', ha='center', va='center', fontsize=8)\n",
        "        ax.set_title(f'{name}', fontweight='bold', fontsize=10)\n",
        "fig.suptitle('Feature Importance Comparison Across Models', fontweight='bold', fontsize=13)\n",
        "fig.tight_layout()\n",
        "plt.show()\n",
    ]
})

# ============================================================
# SECTION 11: VISUALISATION GALLERY
# ============================================================
cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "---\n",
        "# 11. Visualisation Gallery\n",
        "---"
    ]
})

cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── Residual plots — all 3 key models ──\n",
        "for m, name in [(m_fe, 'Fixed Effects'), (m_dnn, 'DNN Panel'), (m_hybrid, 'Hybrid')]:\n",
        "    fig = plot_residuals(m)\n",
        "    fig.suptitle(f'Residual Diagnostics — {name}', fontsize=12, fontweight='bold', y=1.02)\n",
        "    plt.show()\n",
    ]
})

cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── Q-Q plots side by side ──\n",
        "fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))\n",
        "from scipy import stats as spstats\n",
        "for ax, m, name in zip(axes, [m_fe, m_dnn, m_hybrid],\n",
        "                        ['Fixed Effects', 'DNN Panel', 'Hybrid']):\n",
        "    e = np.asarray(m.resid_)\n",
        "    spstats.probplot(e, dist='norm', plot=ax)\n",
        "    ax.set_title(f'Q-Q — {name}', fontweight='bold', fontsize=10)\n",
        "fig.suptitle('Normal Q-Q Plots — Model Comparison', fontweight='bold', y=1.03)\n",
        "fig.tight_layout()\n",
        "plt.show()\n",
    ]
})

cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── Actual vs Fitted comparison ──\n",
        "fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))\n",
        "for ax, m, name in zip(axes, [m_fe, m_dnn, m_hybrid],\n",
        "                        ['Fixed Effects', 'DNN Panel', 'Hybrid']):\n",
        "    yh = np.asarray(m.fitted_)\n",
        "    d = m.df_.sort_values([m.unit_, m.time_])\n",
        "    ya = d[m.y_name_].to_numpy(float)[-len(yh):]\n",
        "    ax.scatter(ya, yh, s=12, alpha=0.5, c='steelblue')\n",
        "    lo, hi = min(ya.min(), yh.min()), max(ya.max(), yh.max())\n",
        "    ax.plot([lo, hi], [lo, hi], 'r--', lw=1.2)\n",
        "    ax.set_xlabel('Actual')\n",
        "    ax.set_ylabel('Fitted')\n",
        "    r2_val = getattr(m, 'r2_', np.nan)\n",
        "    if r2_val is None: r2_val = np.nan\n",
        "    ax.set_title(f'{name} (R²={r2_val:.4f})', fontweight='bold', fontsize=10)\n",
        "fig.suptitle('Actual vs Fitted — Model Comparison', fontweight='bold', y=1.03)\n",
        "fig.tight_layout()\n",
        "plt.show()\n",
    ]
})

# ============================================================
# SECTION 12: FINAL COMPARISON TABLE
# ============================================================
cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "---\n",
        "# 12. Full Model Comparison — All 8 Estimators\n",
        "---"
    ]
})

cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── Full regression table: all models ──\n",
        "all_models = [m_pooled, m_fe, m_fe2, m_re, m_mundlak, m_fd, m_dnn, m_hybrid]\n",
        "all_names = ['Pooled', 'FE', 'FE (2-way)', 'RE', 'Mundlak', 'FD', 'DNN', 'Hybrid']\n",
        "\n",
        "print('╔' + '═' * 90 + '╗')\n",
        "print('║' + ' COMPREHENSIVE REGRESSION TABLE — ALL MODELS'.center(90) + '║')\n",
        "print('║' + ' Dr Merwan Roudane — mlpaneldata v0.1.0'.center(90) + '║')\n",
        "print('╚' + '═' * 90 + '╝')\n",
        "print()\n",
        "print(regression_table(all_models, model_names=all_names))\n",
        "print()\n",
        "print('Note: *** p<0.01, ** p<0.05, * p<0.10')\n",
        "print('      Standard errors in parentheses')\n",
        "print('      DNN and Hybrid: coefficients from neural component not shown')\n",
    ]
})

cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── Full fit summary ──\n",
        "print('\\n📊 Model Fit Summary — All Estimators')\n",
        "print('=' * 90)\n",
        "print(summary_table(all_models, model_names=all_names))\n",
    ]
})

cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── Custom comparison table ──\n",
        "comp_rows = []\n",
        "for m, name in zip(all_models, all_names):\n",
        "    e = np.asarray(m.resid_)\n",
        "    yh = np.asarray(m.fitted_)\n",
        "    d = m.df_.sort_values([m.unit_, m.time_])\n",
        "    ya = d[m.y_name_].to_numpy(float)[-len(yh):]\n",
        "    rmse = np.sqrt(np.mean((ya - yh) ** 2))\n",
        "    mae = np.mean(np.abs(ya - yh))\n",
        "    comp_rows.append({\n",
        "        'Model': name,\n",
        "        'N': getattr(m, 'n_obs_', len(e)),\n",
        "        'k': getattr(m, 'k_', ''),\n",
        "        'R²': getattr(m, 'r2_', np.nan),\n",
        "        'Adj R²': getattr(m, 'adj_r2_', np.nan),\n",
        "        'RMSE': rmse,\n",
        "        'MAE': mae,\n",
        "        'AIC': getattr(m, 'aic_', np.nan),\n",
        "        'BIC': getattr(m, 'bic_', np.nan),\n",
        "    })\n",
        "comp_df = pd.DataFrame(comp_rows)\n",
        "print('\\n📊 Comprehensive Model Comparison')\n",
        "print('=' * 100)\n",
        "print(comp_df.to_string(index=False))\n",
    ]
})

cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── Visual comparison: R² and RMSE ──\n",
        "fig, axes = plt.subplots(1, 2, figsize=(14, 5))\n",
        "\n",
        "# R² comparison\n",
        "r2_vals = comp_df['R²'].to_numpy(float)\n",
        "colors = ['steelblue' if r < 0.7 else 'forestgreen' if r < 0.9 else 'gold' for r in r2_vals]\n",
        "axes[0].barh(comp_df['Model'], r2_vals, color=colors)\n",
        "axes[0].set_xlabel('R²')\n",
        "axes[0].set_title('R² by Model', fontweight='bold')\n",
        "for i, v in enumerate(r2_vals):\n",
        "    if not np.isnan(v):\n",
        "        axes[0].text(v + 0.01, i, f'{v:.3f}', va='center', fontsize=9)\n",
        "\n",
        "# RMSE comparison\n",
        "rmse_vals = comp_df['RMSE'].to_numpy(float)\n",
        "colors2 = ['gold' if r < 1.0 else 'forestgreen' if r < 1.5 else 'steelblue' for r in rmse_vals]\n",
        "axes[1].barh(comp_df['Model'], rmse_vals, color=colors2)\n",
        "axes[1].set_xlabel('RMSE')\n",
        "axes[1].set_title('RMSE by Model', fontweight='bold')\n",
        "for i, v in enumerate(rmse_vals):\n",
        "    if not np.isnan(v):\n",
        "        axes[1].text(v + 0.02, i, f'{v:.3f}', va='center', fontsize=9)\n",
        "\n",
        "fig.suptitle('Model Performance Comparison — Dr Merwan Roudane',\n",
        "             fontweight='bold', fontsize=13)\n",
        "fig.tight_layout()\n",
        "plt.show()\n",
    ]
})

# ============================================================
# SECTION 13: AUTOMATED REPORT
# ============================================================
cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "---\n",
        "# 13. Automated Markdown Report\n",
        "---"
    ]
})

cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── Generate automated Markdown report ──\n",
        "report_models = [m_pooled, m_fe, m_re, m_dnn, m_hybrid]\n",
        "\n",
        "rep = (Report('mlpaneldata — Macro Panel Analysis (Real Data)', outdir='report')\n",
        "       .header()\n",
        "       .pretests(df, 'y', X_vars)\n",
        "       .models(report_models)\n",
        "       .posttests(m_hybrid)\n",
        "       .plots(m_hybrid)\n",
        "       .persistent_filter_demo())\n",
        "\n",
        "report_path = rep.render()\n",
        "print(f'✅ Report generated at: {report_path}')\n",
        "print(f'   Contains: Markdown + all PNG figures')\n",
    ]
})

# ============================================================
# FINAL SUMMARY
# ============================================================
cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "---\n",
        "# Summary & Conclusions\n",
        "---\n",
        "\n",
        "### Models Estimated\n",
        "\n",
        "| # | Model | Type | Paper |\n",
        "|---|-------|------|-------|\n",
        "| 1 | Pooled OLS | Linear | Classical |\n",
        "| 2 | Fixed Effects (within) | Linear | Classical |\n",
        "| 3 | Two-Way Fixed Effects | Linear | Classical |\n",
        "| 4 | Random Effects (Swamy–Arora) | Linear | Classical |\n",
        "| 5 | Mundlak (CRE) | Linear | Mundlak (1978) |\n",
        "| 6 | First Differences | Linear | Classical |\n",
        "| 7 | Deep NN Panel | Neural | Chronopoulos et al. (2023) |\n",
        "| 8 | Interpretable NN (INN) | Neural | Yang, Zheng & E (2020) |\n",
        "| 9 | Hybrid FE + DNN | Semi-parametric | mlpaneldata |\n",
        "\n",
        "### Tests Performed\n",
        "\n",
        "- **16+ pre-estimation tests**: VIF, Jarque–Bera, Shapiro, Pesaran CD, Friedman, Frees, F-test FE, BP-LM RE, Hausman, Chow, BP het, White het, Wooldridge, IPS, LLC, CIPS, RESET\n",
        "- **8 post-estimation tests**: JB, Shapiro, Ljung–Box, DW, BP resid, White resid, Pesaran CD resid, RESET\n",
        "\n",
        "### Diagnostics\n",
        "\n",
        "- Partial derivatives (autograd / coefficients)\n",
        "- Marginal effects (overall, by unit, by time)\n",
        "- Permutation importance\n",
        "- Gradient × input importance\n",
        "- Unit fixed effects\n",
        "\n",
        "### Visualisations\n",
        "\n",
        "- Correlation matrix, time series, distributions, scatter plots\n",
        "- 9-panel diagnostic dashboards\n",
        "- Residual plots, Q-Q plots\n",
        "- PDP + ICE curves\n",
        "- Persistent Change Filter trajectories\n",
        "- Feature importance bar charts\n",
        "- Heterogeneity (fitted vs actual by unit)\n",
        "- Coefficient stability across units\n",
        "- R² and RMSE comparison charts\n",
        "\n",
        "---\n",
        "\n",
        "> **Author:** Dr Merwan Roudane  \n",
        "> **Email:** merwanroudane920@gmail.com  \n",
        "> **Library:** `mlpaneldata` v0.1.0  \n",
        "> **GitHub:** https://github.com/merwanroudane/mlpaneldata  \n",
        ">\n",
        "> Built on two state-of-the-art papers:\n",
        "> 1. Yang, Zheng & E (2020) — Interpretable Neural Networks for Panel Data\n",
        "> 2. Chronopoulos et al. (2023) — Deep Neural Network Estimation in Panel Data Models"
    ]
})
