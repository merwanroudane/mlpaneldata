"""
Part 04: Linear Panel Models (Pooled, FE, RE, Mundlak, FD)
"""

cells = []

cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "---\n",
        "# 4. Linear Panel Estimators\n",
        "---\n",
        "\n",
        "| Model | Equation | Key assumption |\n",
        "|-------|----------|---------------|\n",
        "| **Pooled OLS** | y_it = X'β + ε_it | No individual effects |\n",
        "| **Fixed Effects** | y_it = α_i + X'β + ε_it | α_i correlated with X |\n",
        "| **Random Effects** | y_it = α + u_i + X'β + ε_it | u_i uncorrelated with X |\n",
        "| **Mundlak (CRE)** | y_it = X'β + X̄'γ + ε_it | Correlated random effects |\n",
        "| **First Differences** | Δy_it = ΔX'β + Δε_it | Removes time-invariant effects |"
    ]
})

# ---------- Pooled OLS ----------
cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── 4.1 Pooled OLS ──\n",
        "m_pooled = PooledOLS().fit(df, y='y', X=X_vars, unit='unit', time='time')\n",
        "\n",
        "print('╔' + '═' * 60 + '╗')\n",
        "print('║' + ' MODEL 1: POOLED OLS'.center(60) + '║')\n",
        "print('╚' + '═' * 60 + '╝')\n",
        "print(m_pooled.summary())\n",
    ]
})

# ---------- Fixed Effects ----------
cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── 4.2 Fixed Effects (within estimator) ──\n",
        "m_fe = FixedEffects(entity_effects=True, time_effects=False).fit(\n",
        "    df, y='y', X=X_vars, unit='unit', time='time')\n",
        "\n",
        "print('╔' + '═' * 60 + '╗')\n",
        "print('║' + ' MODEL 2: FIXED EFFECTS (WITHIN)'.center(60) + '║')\n",
        "print('╚' + '═' * 60 + '╝')\n",
        "print(m_fe.summary())\n",
    ]
})

cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── 4.2b Two-way Fixed Effects (entity + time) ──\n",
        "m_fe2 = FixedEffects(entity_effects=True, time_effects=True).fit(\n",
        "    df, y='y', X=X_vars, unit='unit', time='time')\n",
        "\n",
        "print('╔' + '═' * 60 + '╗')\n",
        "print('║' + ' MODEL 2b: TWO-WAY FIXED EFFECTS'.center(60) + '║')\n",
        "print('╚' + '═' * 60 + '╝')\n",
        "print(m_fe2.summary())\n",
    ]
})

# ---------- Random Effects ----------
cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── 4.3 Random Effects (Swamy–Arora) ──\n",
        "m_re = RandomEffects().fit(df, y='y', X=X_vars, unit='unit', time='time')\n",
        "\n",
        "print('╔' + '═' * 60 + '╗')\n",
        "print('║' + ' MODEL 3: RANDOM EFFECTS (SWAMY–ARORA)'.center(60) + '║')\n",
        "print('╚' + '═' * 60 + '╝')\n",
        "print(m_re.summary())\n",
        "print(f'\\n  θ (quasi-demean) = {m_re.theta_:.4f}')\n",
        "print(f'  σ_u = {m_re.sigma_u_:.4f}  (between std)')\n",
        "print(f'  σ_e = {m_re.sigma_e_:.4f}  (within std)')\n",
    ]
})

# ---------- Mundlak ----------
cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── 4.4 Mundlak (Correlated Random Effects) ──\n",
        "m_mundlak = Mundlak().fit(df, y='y', X=X_vars, unit='unit', time='time')\n",
        "\n",
        "print('╔' + '═' * 60 + '╗')\n",
        "print('║' + ' MODEL 4: MUNDLAK (CRE)'.center(60) + '║')\n",
        "print('╚' + '═' * 60 + '╝')\n",
        "print(m_mundlak.summary())\n",
    ]
})

# ---------- First Differences ----------
cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── 4.5 First Differences ──\n",
        "m_fd = FirstDifferences().fit(df, y='y', X=X_vars, unit='unit', time='time')\n",
        "\n",
        "print('╔' + '═' * 60 + '╗')\n",
        "print('║' + ' MODEL 5: FIRST DIFFERENCES'.center(60) + '║')\n",
        "print('╚' + '═' * 60 + '╝')\n",
        "print(m_fd.summary())\n",
    ]
})
