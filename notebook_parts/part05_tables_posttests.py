"""
Part 05: Regression Tables & Post-Estimation Tests for Linear Models
"""

cells = []

cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "---\n",
        "# 5. Publication-Quality Regression Tables\n",
        "---"
    ]
})

cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── Side-by-side regression table (all linear models) ──\n",
        "linear_models = [m_pooled, m_fe, m_re, m_mundlak, m_fd]\n",
        "linear_names = ['Pooled OLS', 'FE (within)', 'RE (Swamy)', 'Mundlak', 'First Diff']\n",
        "\n",
        "print('╔' + '═' * 80 + '╗')\n",
        "print('║' + ' REGRESSION TABLE — LINEAR PANEL MODELS'.center(80) + '║')\n",
        "print('║' + ' Dr Merwan Roudane — mlpaneldata'.center(80) + '║')\n",
        "print('╚' + '═' * 80 + '╝')\n",
        "print()\n",
        "print(regression_table(linear_models, model_names=linear_names))\n",
        "print()\n",
        "print('Note: *** p<0.01, ** p<0.05, * p<0.10. Standard errors in parentheses.')\n",
    ]
})

cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── Fit summary table ──\n",
        "print('\\n📊 Model Fit Summary')\n",
        "print('=' * 80)\n",
        "print(summary_table(linear_models, model_names=linear_names))\n",
    ]
})

cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "---\n",
        "# 6. Post-Estimation Tests — Linear Models\n",
        "---"
    ]
})

cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── Post-estimation tests for Fixed Effects model ──\n",
        "print('╔' + '═' * 70 + '╗')\n",
        "print('║' + ' POST-ESTIMATION TESTS — FIXED EFFECTS'.center(70) + '║')\n",
        "print('╚' + '═' * 70 + '╝')\n",
        "post_fe = full_posttest_suite(m_fe)\n",
        "print(post_fe.summary())\n",
    ]
})

cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── Post-estimation tests for Random Effects model ──\n",
        "print('╔' + '═' * 70 + '╗')\n",
        "print('║' + ' POST-ESTIMATION TESTS — RANDOM EFFECTS'.center(70) + '║')\n",
        "print('╚' + '═' * 70 + '╝')\n",
        "post_re = full_posttest_suite(m_re)\n",
        "print(post_re.summary())\n",
    ]
})

cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── Post-estimation for all 5 linear models ──\n",
        "print('\\n📋 Post-Test Comparison Across Linear Models')\n",
        "print('=' * 60)\n",
        "for m, name in zip(linear_models, linear_names):\n",
        "    post = full_posttest_suite(m)\n",
        "    rmse = post.metrics.get('RMSE', np.nan)\n",
        "    r2   = post.metrics.get('R2', np.nan)\n",
        "    print(f'  {name:20s}  RMSE={rmse:.4f}  R²={r2:.4f}')\n",
    ]
})

# ── Residual diagnostic visualisations for FE ──
cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "### 6.1 Residual Diagnostics — Fixed Effects"
    ]
})

cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── Residual plots for FE ──\n",
        "fig = plot_residuals(m_fe)\n",
        "fig.suptitle('Residual Diagnostics — Fixed Effects', fontsize=13, fontweight='bold', y=1.02)\n",
        "plt.show()\n",
    ]
})

cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── Q-Q plot for FE ──\n",
        "fig = plot_qq(m_fe)\n",
        "plt.show()\n",
    ]
})

cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── Coefficient stability across countries ──\n",
        "fig = plot_coefficient_stability(df, y='y', X=X_vars, unit='unit', time='time')\n",
        "plt.show()\n",
    ]
})

cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── Unit-level fixed effects ──\n",
        "ue = unit_effects(m_fe)\n",
        "fig, ax = plt.subplots(figsize=(10, 5))\n",
        "ue.sort_values().plot(kind='barh', ax=ax, color='steelblue')\n",
        "ax.axvline(0, color='red', lw=0.8)\n",
        "ax.set_title('Estimated Unit Fixed Effects (Country-Level)', fontweight='bold')\n",
        "ax.set_xlabel('Fixed Effect (mean residual)')\n",
        "fig.tight_layout()\n",
        "plt.show()\n",
    ]
})

cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── Full 9-panel dashboard for FE ──\n",
        "fig = diagnostic_dashboard(m_fe)\n",
        "plt.show()\n",
    ]
})
