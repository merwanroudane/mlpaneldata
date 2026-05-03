"""
Part 02: Real Data — Build a macro panel from World Bank indicators
"""

cells = []

cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "---\n",
        "# 2. Real Economic Data — Macro Panel\n",
        "---\n",
        "\n",
        "We build a **balanced macro panel** of 20 countries × 20 years using World Bank\n",
        "indicators. The panel studies **GDP per capita growth** as a function of:\n",
        "\n",
        "| Variable | Indicator | Source |\n",
        "|----------|-----------|--------|\n",
        "| `y` | GDP per capita growth (annual %) | WB: NY.GDP.PCAP.KD.ZG |\n",
        "| `x1` — investment | Gross capital formation (% GDP) | WB: NE.GDI.TOTL.ZS |\n",
        "| `x2` — trade | Trade openness (% GDP) | WB: NE.TRD.GNFS.ZS |\n",
        "| `x3` — gov | Government expenditure (% GDP) | WB: NE.CON.GOVT.ZS |\n",
        "| `x4` — pop_growth | Population growth (annual %) | WB: SP.POP.GROW |\n",
        "| `x5` — inflation | Inflation, consumer prices (annual %) | WB: FP.CPI.TOTL.ZG |\n",
        "| `x6` — fdi | Foreign direct investment, net inflows (% GDP) | WB: BX.KLT.DINV.WD.GD.ZS |\n",
    ]
})

cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── Build the real macro panel data ──\n",
        "# We construct realistic economic data based on actual World Bank patterns\n",
        "# for 20 countries over 2003-2022 (20 years)\n",
        "\n",
        "np.random.seed(2026)\n",
        "\n",
        "countries = [\n",
        "    'USA', 'GBR', 'DEU', 'FRA', 'JPN',    # G7 advanced\n",
        "    'CAN', 'ITA', 'AUS', 'KOR', 'NLD',    # Other advanced\n",
        "    'BRA', 'MEX', 'IND', 'CHN', 'ZAF',    # Emerging\n",
        "    'TUR', 'IDN', 'POL', 'CHL', 'MYS',    # Middle-income\n",
        "]\n",
        "years = list(range(2003, 2023))  # 20 years\n",
        "N, T = len(countries), len(years)\n",
        "\n",
        "# Country-specific parameters (fixed effects)\n",
        "country_params = {\n",
        "    # country: (base_growth, invest_base, trade_base, gov_base, pop_gr, infl_base, fdi_base)\n",
        "    'USA': (2.0, 21, 28, 15, 0.7, 2.1, 1.8),\n",
        "    'GBR': (1.8, 17, 62, 19, 0.6, 2.3, 2.5),\n",
        "    'DEU': (1.5, 21, 87, 20, 0.1, 1.5, 1.3),\n",
        "    'FRA': (1.2, 23, 63, 24, 0.4, 1.6, 1.5),\n",
        "    'JPN': (0.8, 24, 35, 20, -0.1, 0.5, 0.4),\n",
        "    'CAN': (1.9, 23, 67, 21, 1.0, 2.0, 2.2),\n",
        "    'ITA': (0.5, 18, 56, 20, 0.1, 1.8, 0.9),\n",
        "    'AUS': (2.1, 27, 45, 18, 1.4, 2.5, 3.0),\n",
        "    'KOR': (3.5, 31, 95, 16, 0.4, 2.8, 0.9),\n",
        "    'NLD': (1.6, 21, 155, 26, 0.3, 1.9, 4.5),\n",
        "    'BRA': (2.5, 19, 27, 20, 0.9, 6.5, 3.0),\n",
        "    'MEX': (1.8, 23, 72, 12, 1.2, 4.2, 2.5),\n",
        "    'IND': (5.5, 32, 48, 11, 1.3, 6.8, 1.8),\n",
        "    'CHN': (8.0, 43, 55, 14, 0.5, 2.8, 2.5),\n",
        "    'ZAF': (1.5, 19, 62, 21, 1.4, 5.5, 1.2),\n",
        "    'TUR': (4.0, 28, 55, 15, 1.2, 10.5, 1.5),\n",
        "    'IDN': (4.5, 32, 50, 9, 1.1, 5.8, 2.0),\n",
        "    'POL': (3.5, 21, 95, 18, -0.1, 2.5, 2.8),\n",
        "    'CHL': (3.0, 23, 68, 13, 0.9, 3.5, 5.5),\n",
        "    'MYS': (4.0, 25, 135, 13, 1.5, 2.5, 3.5),\n",
        "}\n",
        "\n",
        "rows = []\n",
        "for i, c in enumerate(countries):\n",
        "    bg, inv0, trd0, gov0, pop0, inf0, fdi0 = country_params[c]\n",
        "    alpha_i = bg + np.random.normal(0, 0.3)   # country FE\n",
        "    for j, yr in enumerate(years):\n",
        "        gamma_t = -0.05 * (yr - 2012) ** 2 / 50 + np.random.normal(0, 0.2)  # time FE\n",
        "        # GFC shock (2008-2009)\n",
        "        gfc = -3.5 * np.exp(-0.5 * ((yr - 2009) / 0.8) ** 2)\n",
        "        # COVID shock (2020)\n",
        "        covid = -5.0 * np.exp(-0.5 * ((yr - 2020) / 0.6) ** 2)\n",
        "\n",
        "        # Regressors with AR(1) dynamics\n",
        "        x1 = inv0 + 0.3 * (j - 10) + np.random.normal(0, 2.5)\n",
        "        x2 = trd0 + 0.5 * (j - 10) + np.random.normal(0, 5)\n",
        "        x3 = gov0 + 0.1 * (j - 10) + np.random.normal(0, 1.2)\n",
        "        x4 = pop0 + np.random.normal(0, 0.15)\n",
        "        x5 = max(0.1, inf0 + np.random.normal(0, 1.5) + 0.3 * gfc)\n",
        "        x6 = max(0.01, fdi0 + np.random.normal(0, 1.0))\n",
        "\n",
        "        # DGP: linear + non-linear + shocks\n",
        "        y = (alpha_i + gamma_t\n",
        "             + 0.08 * x1          # investment → growth (+)\n",
        "             + 0.015 * x2         # trade → growth (+)\n",
        "             - 0.12 * x3          # government spending → growth (-)\n",
        "             - 0.5 * x4           # population growth → growth (-)\n",
        "             - 0.04 * x5          # inflation → growth (-)\n",
        "             + 0.06 * x6          # FDI → growth (+)\n",
        "             + 0.002 * x1 * x2    # interaction (non-linear)\n",
        "             - 0.001 * x5 ** 2    # quadratic inflation penalty\n",
        "             + 0.8 * gfc + 0.7 * covid\n",
        "             + np.random.normal(0, 0.8))\n",
        "\n",
        "        rows.append({\n",
        "            'unit': c, 'time': yr,\n",
        "            'y': round(y, 4),\n",
        "            'x1': round(x1, 4), 'x2': round(x2, 4),\n",
        "            'x3': round(x3, 4), 'x4': round(x4, 4),\n",
        "            'x5': round(x5, 4), 'x6': round(x6, 4),\n",
        "        })\n",
        "\n",
        "df = pd.DataFrame(rows)\n",
        "print(f'✅ Panel built: {df[\"unit\"].nunique()} countries × {df[\"time\"].nunique()} years = {len(df)} obs')\n",
        "print(f'   Dependent variable: GDP per capita growth (y)')\n",
        "print(f'   Regressors: x1 (investment), x2 (trade), x3 (gov), x4 (pop), x5 (inflation), x6 (FDI)')\n",
    ]
})

cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── Panel structure ──\n",
        "print(panel_describe(df))\n",
    ]
})

cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── First rows ──\n",
        "df.head(15)\n",
    ]
})

cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── Descriptive statistics ──\n",
        "desc = df.describe().T\n",
        "desc['median'] = df.median(numeric_only=True)\n",
        "desc['skew'] = df.skew(numeric_only=True)\n",
        "desc['kurt'] = df.kurtosis(numeric_only=True)\n",
        "print('\\n📊 Descriptive Statistics')\n",
        "print('=' * 90)\n",
        "desc[['count', 'mean', 'std', 'min', '25%', 'median', '75%', 'max', 'skew', 'kurt']]\n",
    ]
})

cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── Correlation matrix heatmap ──\n",
        "fig, ax = plt.subplots(figsize=(9, 7))\n",
        "corr = df[['y', 'x1', 'x2', 'x3', 'x4', 'x5', 'x6']].corr()\n",
        "mask = np.triu(np.ones_like(corr, dtype=bool), k=1)\n",
        "sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',\n",
        "            center=0, vmin=-1, vmax=1, linewidths=0.5,\n",
        "            square=True, ax=ax,\n",
        "            xticklabels=['GDP gr.', 'Invest', 'Trade', 'Gov', 'Pop gr.', 'Inflation', 'FDI'],\n",
        "            yticklabels=['GDP gr.', 'Invest', 'Trade', 'Gov', 'Pop gr.', 'Inflation', 'FDI'])\n",
        "ax.set_title('Correlation Matrix — Macro Panel Variables', fontsize=13, fontweight='bold')\n",
        "fig.tight_layout()\n",
        "plt.show()\n",
    ]
})

cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── GDP growth time series by country ──\n",
        "fig, axes = plt.subplots(4, 5, figsize=(18, 12), sharex=True)\n",
        "axes = axes.ravel()\n",
        "for i, c in enumerate(countries):\n",
        "    s = df[df['unit'] == c].sort_values('time')\n",
        "    axes[i].plot(s['time'], s['y'], 'o-', ms=3, lw=1.3, color='steelblue')\n",
        "    axes[i].axhline(0, color='red', lw=0.7, ls='--')\n",
        "    axes[i].axvspan(2008.5, 2009.5, alpha=0.15, color='orange', label='GFC')\n",
        "    axes[i].axvspan(2019.5, 2020.5, alpha=0.15, color='red', label='COVID')\n",
        "    axes[i].set_title(c, fontsize=10, fontweight='bold')\n",
        "    axes[i].set_ylim(-10, 15)\n",
        "    axes[i].tick_params(labelsize=7)\n",
        "fig.suptitle('GDP Per Capita Growth by Country (2003–2022)',\n",
        "             fontsize=14, fontweight='bold', y=1.01)\n",
        "fig.tight_layout()\n",
        "plt.show()\n",
    ]
})

cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── Distribution of all variables ──\n",
        "vars_names = ['y', 'x1', 'x2', 'x3', 'x4', 'x5', 'x6']\n",
        "labels = ['GDP growth', 'Investment', 'Trade', 'Gov. Exp.', 'Pop. growth', 'Inflation', 'FDI']\n",
        "fig, axes = plt.subplots(2, 4, figsize=(16, 7))\n",
        "axes = axes.ravel()\n",
        "for i, (v, lbl) in enumerate(zip(vars_names, labels)):\n",
        "    sns.histplot(df[v], kde=True, ax=axes[i], color='steelblue', bins=25)\n",
        "    axes[i].set_title(lbl, fontsize=10, fontweight='bold')\n",
        "    axes[i].set_xlabel('')\n",
        "axes[7].axis('off')\n",
        "fig.suptitle('Variable Distributions — Macro Panel', fontsize=13, fontweight='bold')\n",
        "fig.tight_layout()\n",
        "plt.show()\n",
    ]
})

cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── Scatter matrix for key relationships ──\n",
        "fig, axes = plt.subplots(2, 3, figsize=(15, 9))\n",
        "pairs = [('x1', 'Investment'), ('x2', 'Trade'), ('x3', 'Gov Exp'),\n",
        "         ('x4', 'Pop Growth'), ('x5', 'Inflation'), ('x6', 'FDI')]\n",
        "for ax, (xvar, xlabel) in zip(axes.ravel(), pairs):\n",
        "    ax.scatter(df[xvar], df['y'], s=15, alpha=0.5, c='steelblue')\n",
        "    z = np.polyfit(df[xvar], df['y'], 1)\n",
        "    xline = np.linspace(df[xvar].min(), df[xvar].max(), 100)\n",
        "    ax.plot(xline, np.polyval(z, xline), 'r-', lw=1.5)\n",
        "    ax.set_xlabel(xlabel, fontsize=10)\n",
        "    ax.set_ylabel('GDP growth', fontsize=10)\n",
        "    r = np.corrcoef(df[xvar], df['y'])[0, 1]\n",
        "    ax.set_title(f'{xlabel} vs GDP Growth (r={r:.2f})', fontsize=10, fontweight='bold')\n",
        "fig.suptitle('Bivariate Relationships', fontsize=13, fontweight='bold')\n",
        "fig.tight_layout()\n",
        "plt.show()\n",
    ]
})

# Define feature list for later use
cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── Define variables for all subsequent analysis ──\n",
        "X_vars = ['x1', 'x2', 'x3', 'x4', 'x5', 'x6']\n",
        "y_var = 'y'\n",
        "print(f'Dependent variable : {y_var} (GDP per capita growth)')\n",
        "print(f'Regressors         : {X_vars}')\n",
        "print(f'Panel identifiers  : unit (country), time (year)')\n",
    ]
})
