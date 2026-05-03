"""
Part 03: Full Pre-Estimation Test Suite
"""

cells = []

cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "---\n",
        "# 3. Pre-Estimation Tests (16+ Diagnostics)\n",
        "---\n",
        "\n",
        "Before estimating any model, we run the **full pre-estimation test suite**\n",
        "to guide our model selection:\n",
        "\n",
        "| Category | Tests | Purpose |\n",
        "|----------|-------|--------|\n",
        "| Multicollinearity | VIF | Check regressor collinearity |\n",
        "| Normality | Jarque–Bera, Shapiro | Distribution of y |\n",
        "| Cross-sectional dependence | Pesaran CD, Friedman, Frees | Correlated errors across units |\n",
        "| Fixed effects | F-test, BP-LM, Hausman | FE vs RE vs Pooled |\n",
        "| Poolability | Chow | Slope homogeneity |\n",
        "| Heteroskedasticity | BP, White | Variance of errors |\n",
        "| Serial correlation | Wooldridge | AR(1) in errors |\n",
        "| Unit root | IPS, LLC, Pesaran CIPS | Stationarity of y |\n",
        "| Linearity | RESET | Linear vs non-linear specification |"
    ]
})

cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── Run the FULL pre-test suite ──\n",
        "pre = full_pretest_suite(df, y='y', X=X_vars, unit='unit', time='time')\n",
        "\n",
        "print('╔' + '═' * 78 + '╗')\n",
        "print('║' + ' PRE-ESTIMATION TEST RESULTS'.center(78) + '║')\n",
        "print('║' + ' mlpaneldata — Dr Merwan Roudane'.center(78) + '║')\n",
        "print('╚' + '═' * 78 + '╝')\n",
        "print()\n",
        "print(pre.summary())\n",
    ]
})

cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── Variance Inflation Factors (VIF) ──\n",
        "print('\\n📊 Variance Inflation Factors (VIF)')\n",
        "print('=' * 40)\n",
        "print('Rule of thumb: VIF > 10 → serious multicollinearity')\n",
        "print('               VIF > 5  → moderate concern\\n')\n",
        "print(pre.vif_table.to_string(index=False))\n",
    ]
})

cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── ADF unit root tests per country (first 20) ──\n",
        "print('\\n📊 Augmented Dickey-Fuller (ADF) Test per Country')\n",
        "print('=' * 55)\n",
        "print(pre.adf_table.to_string(index=False))\n",
        "\n",
        "n_stat = pre.adf_table['stationary'].sum()\n",
        "print(f'\\n→ {n_stat}/{len(pre.adf_table)} units show stationarity at 5% level')\n",
    ]
})

cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── Pre-test summary DataFrame for export ──\n",
        "pre_df = pre.to_frame()\n",
        "print('\\n📋 Full Pre-Test Results (DataFrame format)')\n",
        "pre_df\n",
    ]
})

cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "### Interpretation of Pre-Tests\n",
        "\n",
        "> Based on the pre-test results, we can draw the following conclusions:\n",
        ">\n",
        "> - **Hausman test** → guides FE vs RE choice\n",
        "> - **Pesaran CD** → if significant, we need CSD-robust estimators\n",
        "> - **RESET** → if rejected, non-linear models (NN) are warranted\n",
        "> - **Unit root tests** → if non-stationary, consider first differences\n",
        "> - **VIF** → if high, consider dropping collinear regressors\n",
        ">\n",
        "> We proceed with all estimators to compare them comprehensively."
    ]
})
