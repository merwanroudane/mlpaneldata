"""
Part 01: Title Page, Author Info & Environment Setup
"""

cells = []

# ============================================================
# TITLE CELL
# ============================================================
cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "# 📊 `mlpaneldata` — Complete Tutorial & Demonstration\n",
        "## Hybrid Machine-Learning / Econometric Panel-Data Library\n",
        "\n",
        "---\n",
        "\n",
        "**Author:** Dr Merwan Roudane  \n",
        "**Email:** merwanroudane920@gmail.com  \n",
        "**GitHub:** https://github.com/merwanroudane/mlpaneldata  \n",
        "**Version:** 0.1.0  \n",
        "**Date:** May 2026  \n",
        "\n",
        "---\n",
        "\n",
        "### 📋 Table of Contents\n",
        "\n",
        "| # | Section | Content |\n",
        "|---|---------|--------|\n",
        "| 1 | **Setup & Data** | Install, import, load real World Bank macro panel |\n",
        "| 2 | **Data Exploration** | Panel structure, summary statistics, visualisation |\n",
        "| 3 | **Pre-Estimation Tests** | 16+ diagnostic tests (VIF, Hausman, unit root, ...) |\n",
        "| 4 | **Linear Models** | Pooled OLS, Fixed Effects, Random Effects, Mundlak, FD |\n",
        "| 5 | **Regression Tables** | Publication-quality side-by-side coefficients |\n",
        "| 6 | **Post-Estimation Tests** | Residual diagnostics for linear models |\n",
        "| 7 | **Deep NN Panel** | Common + idiosyncratic DNN (Chronopoulos et al., 2023) |\n",
        "| 8 | **Interpretable NN** | INN with Persistent Change Filter (Yang et al., 2020) |\n",
        "| 9 | **Hybrid Linear + NN** | Semi-parametric FE + DNN panel estimator |\n",
        "| 10 | **Diagnostics** | Partial derivatives, marginal effects, importance |\n",
        "| 11 | **Visualisation Gallery** | Dashboards, PDP, PCF, heterogeneity plots |\n",
        "| 12 | **Model Comparison** | Full table with all 8 estimators side-by-side |\n",
        "| 13 | **Report Generation** | Automated Markdown report |\n",
        "\n",
        "---\n",
        "\n",
        "> **Papers implemented:**\n",
        "> 1. Yang, Zheng & E (2020) — *Interpretable Neural Networks for Panel Data* (arXiv:2010.05311)\n",
        "> 2. Chronopoulos, Chrysikou, Kapetanios, Mitchell & Raftapostolos (2023) — *Deep NN Panel Estimation* (arXiv:2305.19921)\n",
    ]
})

# ============================================================
# SETUP
# ============================================================
cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "---\n",
        "# 1. Setup & Environment\n",
        "---"
    ]
})

cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── Install mlpaneldata (if not already installed) ──\n",
        "# !pip install mlpaneldata\n",
        "# Or from source:\n",
        "# !pip install -e /path/to/mlpaneldata\n",
        "\n",
        "import os\n",
        "os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'\n",
        "os.environ['OMP_NUM_THREADS'] = '1'\n",
        "\n",
        "%matplotlib inline\n",
        "import warnings\n",
        "warnings.filterwarnings('ignore')\n",
        "import gc\n",
        "\n",
        "import numpy as np\n",
        "import pandas as pd\n",
        "import matplotlib\n",
        "import matplotlib.pyplot as plt\n",
        "import seaborn as sns\n",
        "import torch\n",
        "\n",
        "# ── Force LIGHT theme for all plots ──\n",
        "plt.style.use('default')\n",
        "matplotlib.rcParams.update({\n",
        "    'figure.facecolor': 'white',\n",
        "    'axes.facecolor': 'white',\n",
        "    'savefig.facecolor': 'white',\n",
        "    'figure.dpi': 100,\n",
        "    'savefig.dpi': 150,\n",
        "    'axes.spines.top': False,\n",
        "    'axes.spines.right': False,\n",
        "    'font.size': 11,\n",
        "    'axes.titlesize': 13,\n",
        "    'axes.labelsize': 11,\n",
        "    'figure.max_open_warning': 0,\n",
        "})\n",
        "sns.set_theme(style='whitegrid', context='notebook',\n",
        "              palette='colorblind',\n",
        "              rc={'figure.facecolor': 'white',\n",
        "                  'axes.facecolor': 'white'})\n",
        "\n",
        "pd.set_option('display.max_columns', 30)\n",
        "pd.set_option('display.width', 120)\n",
        "pd.set_option('display.float_format', '{:.4f}'.format)\n",
        "\n",
        "print('Core libraries loaded')\n",
        "print(f'   NumPy     : {np.__version__}')\n",
        "print(f'   Pandas    : {pd.__version__}')\n",
        "print(f'   PyTorch   : {torch.__version__}')\n",
        "print(f'   Matplotlib: {matplotlib.__version__}')\n",
    ]
})

cells.append({
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# ── Import mlpaneldata ──\n",
        "from mlpaneldata.data import simulate_panel, balance_panel, panel_describe, lag_panel\n",
        "from mlpaneldata.models import (\n",
        "    PooledOLS, FixedEffects, RandomEffects, Mundlak, FirstDifferences,\n",
        "    PersistentChangeFilter, INNPanel, DNNPanel, HybridPanel,\n",
        ")\n",
        "from mlpaneldata.tests import full_pretest_suite, full_posttest_suite\n",
        "from mlpaneldata.diagnostics import (\n",
        "    partial_derivatives, marginal_effects,\n",
        "    permutation_importance, gradient_importance, unit_effects,\n",
        ")\n",
        "from mlpaneldata.plots import (\n",
        "    plot_residuals, plot_qq, plot_pdp, plot_persistent_filter,\n",
        "    plot_training_history, plot_partial_derivatives,\n",
        "    plot_coefficient_stability, plot_heterogeneity,\n",
        "    plot_forecast, plot_importance, diagnostic_dashboard,\n",
        ")\n",
        "from mlpaneldata.tables import regression_table, summary_table, diagnostic_table\n",
        "from mlpaneldata.reports import Report\n",
        "\n",
        "print('✅ mlpaneldata library loaded successfully!')\n",
        "print(f'   Version: 0.1.0')\n",
        "print(f'   Author : Dr Merwan Roudane')\n",
    ]
})
