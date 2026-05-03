# mlpaneldata

> **Hybrid Machine-Learning / Econometric Panel-Data Library**
> Built on top of two state-of-the-art papers and the classical
> econometric toolbox. One package — every test, every plot, every
> diagnostic, every model.

[![PyPI](https://img.shields.io/pypi/v/mlpaneldata?color=blue&label=PyPI)](https://pypi.org/project/mlpaneldata/)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue)](https://pypi.org/project/mlpaneldata/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/merwanroudane/mlpaneldata/blob/main/LICENSE)
[![Status](https://img.shields.io/badge/status-beta-orange)]()
[![GitHub Pages](https://img.shields.io/badge/docs-GitHub%20Pages-blue)](https://merwanroudane.github.io/mlpaneldata/)

**Author** : Dr Merwan Roudane
**Email**  : <merwanroudane920@gmail.com>
**GitHub** : <https://github.com/merwanroudane/mlpaneldata>
**PyPI**   : <https://pypi.org/project/mlpaneldata/>
**Docs**   : <https://merwanroudane.github.io/mlpaneldata/>

```bash
pip install mlpaneldata
```

---

## Table of contents

1. [Why mlpaneldata?](#why-mlpaneldata)
2. [What's inside](#whats-inside)
3. [Installation](#installation)
4. [Quick start](#quick-start)
5. [The models](#the-models)
   * 5.1 [Linear panel estimators](#51-linear-panel-estimators)
   * 5.2 [Persistent Change Filter (paper 1)](#52-persistent-change-filter-paper-1)
   * 5.3 [Interpretable Neural Network (INN, paper 1)](#53-interpretable-neural-network-inn-paper-1)
   * 5.4 [Deep NN Panel — common + idiosyncratic (paper 2)](#54-deep-nn-panel--common--idiosyncratic-paper-2)
   * 5.5 [Hybrid Linear + NN](#55-hybrid-linear--nn)
6. [Pre-estimation tests](#pre-estimation-tests)
7. [Post-estimation tests](#post-estimation-tests)
8. [Diagnostics](#diagnostics)
9. [Plots & visualisations](#plots--visualisations)
10. [Tables](#tables)
11. [One-shot reports](#one-shot-reports)
12. [Recommended workflow](#recommended-workflow)
13. [Full API reference](#full-api-reference)
14. [Examples](#examples)
15. [FAQ & troubleshooting](#faq--troubleshooting)
16. [References](#references)
17. [How to cite](#how-to-cite)
18. [License](#license)

---

## Why mlpaneldata?

Most empirical economists pick *either* a classical linear panel model
(pooled / FE / RE) *or* a black-box ML model — and end up writing 200 lines
of glue code for every project just to test, plot, and report results.

`mlpaneldata` collapses that whole workflow into a few lines:

```python
from mlpaneldata.data    import simulate_panel
from mlpaneldata.models  import HybridPanel
from mlpaneldata.tests   import full_pretest_suite, full_posttest_suite
from mlpaneldata.tables  import regression_table
from mlpaneldata.plots   import diagnostic_dashboard

df  = simulate_panel(n_units=30, n_periods=40, n_features=6, seed=0)
pre = full_pretest_suite(df, "y", ["x1","x2","x3","x4","x5","x6"])
print(pre.summary())                                        # 16+ tests in one go

m = HybridPanel(linear_part="within", nn_part="dnn_panel",
                nn_kwargs=dict(hidden=(64,64), epochs=200)
                ).fit(df, "y", ["x1","x2","x3","x4","x5","x6"])

print(regression_table([m]))                                # publication-quality table
print(full_posttest_suite(m).summary())                     # residual diagnostics
diagnostic_dashboard(m, save="dashboard.png")               # 9-panel dashboard
```

Two state-of-the-art neural-network panel methodologies are implemented
*from the original papers*:

| Paper | Method | Key idea | Module |
|-------|--------|----------|--------|
| Yang, Zheng & E (2020) — arXiv:2010.05311 | **Interpretable NN with Persistent Change Filters** | Network = log-reg of a small set of *interpretable* features; PCF ``D({x}) = p_T - q_T`` learns the duration of persistent jumps in time-series cross-sectional data | `models.inn`, `models.filters` |
| Chronopoulos, Chrysikou, Kapetanios, Mitchell & Raftapostolos (2023) — arXiv:2305.19921 | **Deep NN Panel Estimator** | ``y_it = h(x_it; θ) + h_i(x_it; θ_i) + ε_it`` — pooled common component plus per-unit idiosyncratic head | `models.dnn_panel` |

…plus a hybrid estimator that combines a linear panel model with a neural
component on the residuals (à la partially linear / semi-parametric panel).

---

## What's inside

```
mlpaneldata/
├── data.py                 # simulate_panel, balance_panel, lag_panel, panel_describe
├── models/
│   ├── linear.py           # Pooled, FE, RE, Mundlak, FD
│   ├── filters.py          # PersistentChangeFilter
│   ├── inn.py              # INNPanel
│   ├── dnn_panel.py        # DNNPanel
│   └── hybrid.py           # HybridPanel
├── tests/
│   ├── pretests.py         # 16+ pre-estimation tests
│   └── posttests.py        # residual & forecast tests
├── diagnostics.py          # partial derivatives, importance, marginal effects
├── plots.py                # 11 plotting routines + dashboard
├── tables.py               # publication-quality regression tables
├── reports.py              # Markdown / HTML report builder
└── utils.py
```

Total :

* **8 estimators**
* **16+ pre-estimation tests**
* **8 post-estimation tests**
* **5 diagnostic helpers**
* **11 plotting routines + dashboard**
* **3 table builders + Markdown report**

---

## Installation

### From PyPI (once published)

```bash
pip install mlpaneldata
```

### From source (recommended while in beta)

```bash
git clone https://github.com/merwanroudane/mlpaneldata.git
cd mlpaneldata
pip install -e .
```

### Dependencies

`numpy`, `pandas`, `scipy`, `scikit-learn`, `statsmodels`, `matplotlib`,
`seaborn`, `torch>=1.13`, `tabulate`, `linearmodels`, `tqdm`. They are
installed automatically.

---

## Quick start

### 1. Build a panel (or load your own)

```python
from mlpaneldata.data import simulate_panel, panel_describe

df = simulate_panel(
    n_units=40, n_periods=30, n_features=5,
    nonlinear=True,        # add a non-linear DGP component
    rho_unit=0.6,          # cross-sectional dependence
    rho_time=0.3,          # AR(1) regressors
    seed=42,
)
print(panel_describe(df))
```

Your own data only needs to be a ``DataFrame`` with three special columns
(default names ``unit``, ``time`` plus the dependent variable ``y``).

### 2. Run **all** pre-tests

```python
from mlpaneldata.tests import full_pretest_suite

pre = full_pretest_suite(df, y="y",
                          X=["x1","x2","x3","x4","x5"],
                          unit="unit", time="time")
print(pre.summary())
print(pre.vif_table)             # multicollinearity
print(pre.adf_table.head())      # unit-by-unit ADF
```

Output (example):

```
| test                           |     stat |   p-value | df | decision               |
|--------------------------------|----------|-----------|----|------------------------|
| Jarque–Bera (normality)        |   1.0208 |    0.6003 |  2 | Normal                 |
| Pesaran CD (cross-sec dep.)    |   5.5722 |    0.0000 |    | Cross-sec dependence   |
| F-test (FE significance)       |   9.0114 |    0.0000 |  9 | FE significant         |
| Hausman (FE vs RE)             |   0.6411 |    0.8870 |  3 | Use RE                 |
| Wooldridge (serial corr.)      |   1.3947 |    0.1631 |    | No SC                  |
| IPS (panel unit root)          |  -5.7139 |    0.0000 |    | Stationary             |
| Pesaran CIPS                   |  -2.181  |    0.4558 |    | Stationary             |
| Ramsey RESET (linearity)       |   3.6321 |    0.0289 |  2 | Mis-specified (try NN) |
…
```

### 3. Estimate any model — uniform API

```python
from mlpaneldata.models import (PooledOLS, FixedEffects, RandomEffects,
                                 Mundlak, FirstDifferences,
                                 INNPanel, DNNPanel, HybridPanel)

models = [
    PooledOLS().fit(df, "y", ["x1","x2","x3","x4","x5"]),
    FixedEffects().fit(df, "y", ["x1","x2","x3","x4","x5"]),
    RandomEffects().fit(df, "y", ["x1","x2","x3","x4","x5"]),
    DNNPanel(hidden=(64,64), epochs=200).fit(df, "y", ["x1","x2","x3","x4","x5"]),
    HybridPanel(linear_part="within", nn_part="dnn_panel",
                nn_kwargs=dict(hidden=(64,64), epochs=200)
                ).fit(df, "y", ["x1","x2","x3","x4","x5"]),
]
```

### 4. Compare with one publication-ready table

```python
from mlpaneldata.tables import regression_table, summary_table
print(regression_table(models, model_names=["Pooled", "FE", "RE", "DNN", "Hybrid"]))
print(summary_table(models))
```

### 5. Post-tests + dashboard

```python
from mlpaneldata.tests import full_posttest_suite
from mlpaneldata.plots import diagnostic_dashboard, plot_partial_derivatives

print(full_posttest_suite(models[-1]).summary())
diagnostic_dashboard(models[-1], save="hybrid_dashboard.png")
plot_partial_derivatives(models[-1], save="hybrid_pd.png")
```

### 6. One-shot Markdown report (everything bundled)

```python
from mlpaneldata.reports import Report

(Report("My panel-data analysis", outdir="report")
   .header()
   .pretests(df, "y", ["x1","x2","x3","x4","x5"])
   .models(models)
   .posttests(models[-1])
   .plots(models[-1])
   .persistent_filter_demo()
   .render())                           # writes report/report.md + PNGs
```

---

## The models

All models share the **same API**:

```python
m = Model(...).fit(df, y, X, unit="unit", time="time")
m.predict(df_new)
m.summary()
```

and expose ``params_``, ``bse_``, ``tvalues_``, ``pvalues_``, ``fitted_``,
``resid_``, ``r2_``, ``adj_r2_``, ``aic_``, ``bic_`` — so the entire
*tests / plots / tables* infrastructure works on any of them.

### 5.1 Linear panel estimators

| Class | Method | Within / between |
|-------|--------|------------------|
| `PooledOLS`        | OLS on stacked data                            | both    |
| `FixedEffects`     | within (one-way / two-way) demeaning           | within  |
| `RandomEffects`    | Swamy–Arora quasi-demeaning                    | both    |
| `Mundlak`          | CRE (slopes + group means as controls)         | both    |
| `FirstDifferences` | Δy on Δx                                       | within  |

```python
FixedEffects(entity_effects=True, time_effects=True).fit(df, "y", X)
```

### 5.2 Persistent Change Filter (paper 1)

```python
from mlpaneldata.models import PersistentChangeFilter
import torch

pcf = PersistentChangeFilter(init_k=0.5)
x   = torch.rand(8, 50)             # 8 sequences of length 50
out = pcf(x)                        # shape (8,) — D({x}) at t=T
trace = pcf.trace(x)                # (8, 50) — full path for plotting
```

Mathematically:

```
p_1     = x_1
p_{t+1} = [1 + k * (x_{t+1} - 1)] * p_t + x_{t+1}
q_1     = 1 - x_1
q_{t+1} = [1 + k * (-x_{t+1})] * q_t + (1 - x_{t+1})
D       = p_T - q_T
```

It captures the *duration* of persistent jumps/drops in a sequence
``x_t ∈ [0, 1]`` and is differentiable everywhere — perfect for autograd.

```python
from mlpaneldata.plots import plot_persistent_filter
plot_persistent_filter(None, save="pcf_demo.png")   # reproduces Fig. 2 of paper 1
```

### 5.3 Interpretable Neural Network (INN, paper 1)

Architecture (Section 2.2 of the paper):

```
g(x; θ) = g⁴ ∘ g³ ∘ g² ∘ g¹ (x)

g¹  decision-tree-like splitting    Sp(x) = sigmoid(c x + d)
g²  sparse dimension reduction      Re(x) = sigmoid(W x + b)   (m → R bottleneck)
g³  persistent change filter        D({h_τ})                    (one PCF per dim)
g⁴  logistic / linear head          with L1 (Lasso) penalty
```

```python
from mlpaneldata.models import INNPanel

inn = INNPanel(
    lags        = 6,        # s = 6 lagged periods stacked as input
    reduced_dim = 8,        # bottleneck width R
    task        = "binary", # or "regression"
    lambda_l1   = 1e-3,     # L1 penalty on the head -> variable selection
    epochs      = 200,
    lr          = 1e-2,
).fit(df, "y", ["x1","x2","x3","x4","x5"])

print(inn.summary())
print(inn.feature_importance())     # |head weight| per interpretable feature
print(inn.k_filter_)                # learned smoothing k of each PCF
```

Use cases :

* Predicting **monthly employment status** from administrative payment
  data (the original application of the paper).
* Any binary or continuous panel outcome where you want a *transparent*
  set of latent features.

### 5.4 Deep NN Panel — common + idiosyncratic (paper 2)

```
y_it = h(x_it; θ) + h_i(x_it; θ_i) + ε_it
```

```python
from mlpaneldata.models import DNNPanel

dnn = DNNPanel(
    hidden        = (64, 64),       # both common trunk and idiosyncratic head
    idiosyncratic = True,
    lambda_idio   = 1e-3,           # ridge on the per-unit head
    epochs        = 300,
    lr            = 1e-3,
    demean_y      = True,           # E(y_i) = 0  (paper assumption)
).fit(df, "y", ["x1","x2","x3","x4","x5"])
```

The neural common trunk plus per-unit head is the parallel, in the
non-linear world, of the linear heterogeneous panel
``y_it = x'_it β + x'_it η_i + ε_it``.

Plug it straight into ``partial_derivatives`` to do **semi-structural
analysis** (Section 4 of paper 2):

```python
from mlpaneldata.diagnostics import partial_derivatives
from mlpaneldata.plots       import plot_partial_derivatives

pd_df = partial_derivatives(dnn)            # ∂ŷ/∂x at every observation
plot_partial_derivatives(dnn, save="pd.png")
```

### 5.5 Hybrid Linear + NN

Two-step semi-parametric panel:

1. Fit linear part (``Pooled`` / ``FE`` / ``RE`` / ``Mundlak`` / ``FD``).
2. Train ``DNNPanel`` (or ``INNPanel``) on the residuals.

```python
from mlpaneldata.models import HybridPanel

m = HybridPanel(
    linear_part = "within",                       # any of pooled|fe|re|mundlak|fd
    nn_part     = "dnn_panel",                    # or "inn"
    linear_kwargs = dict(entity_effects=True),
    nn_kwargs     = dict(hidden=(64,64), epochs=200, lr=1e-3),
).fit(df, "y", X)
```

You get an *interpretable* coefficient table (linear part) **and** a
non-linear residual model (NN part) in one object.

---

## Pre-estimation tests

`full_pretest_suite(df, y, X, unit, time, skip=())` runs every applicable
test and returns a ``PreTestSuite`` you can ``.summary()``,
``.to_frame()``, or step through individually.

| Family | Tests | Decision |
|--------|-------|----------|
| **Multicollinearity**     | `vif_table`                                            | VIF > 10 ⇒ collinear |
| **Normality**             | `jarque_bera_test`, `shapiro_test`                     | reject ⇒ non-normal |
| **Cross-sectional dep.**  | `pesaran_cd_test`, `friedman_test`, `frees_test`       | reject ⇒ CSD present |
| **Fixed effects**         | `f_test_fixed_effects`                                 | reject ⇒ FE significant |
| **Random effects**        | `breusch_pagan_lm_re`                                  | reject ⇒ RE significant |
| **FE vs RE**              | `hausman_test`                                         | reject ⇒ use FE |
| **Poolability**           | `chow_poolability`                                     | reject ⇒ slopes vary |
| **Heteroskedasticity**    | `breusch_pagan_het`, `white_het`                       | reject ⇒ heteroskedastic |
| **Serial correlation**    | `wooldridge_serial`                                    | reject ⇒ AR(1) |
| **Panel unit root**       | `ips_test`, `llc_test`, `pesaran_cips`, `adf_summary`  | reject ⇒ stationary |
| **Linearity**             | `reset_test`                                           | reject ⇒ try NN |

Every test returns a ``TestResult(stat, pvalue, df, decision)`` so you
can act programmatically:

```python
from mlpaneldata.tests.pretests import hausman_test, reset_test

if reset_test(df, "y", X).pvalue < 0.05:
    print("Linearity rejected — switching to a hybrid estimator.")
```

---

## Post-estimation tests

`full_posttest_suite(model)` runs:

* Residual normality — Jarque–Bera, Shapiro
* Residual autocorrelation — Ljung–Box (lag 10), Durbin–Watson
* Residual heteroskedasticity — Breusch–Pagan, White
* Residual cross-sectional dependence — Pesaran CD on residuals
* Linearity — RESET (linear models)
* Plus fit metrics: ``N``, ``RMSE``, ``MAE``, ``R²``, ``AIC``, ``BIC``

Forecast-comparison utilities (call directly):

```python
from mlpaneldata.tests.posttests import diebold_mariano, clark_west
diebold_mariano(e1, e2, h=1)
clark_west(y, yhat_small, yhat_big)
```

---

## Diagnostics

| Function | What it returns |
|----------|-----------------|
| `partial_derivatives(model)`     | ∂ŷ/∂xₖ at every observation (autograd for NN, coefficients for linear) |
| `marginal_effects(model)`        | mean partial derivative — overall, by unit, by time |
| `permutation_importance(model)`  | model-agnostic feature importance via permutation |
| `gradient_importance(model)`     | mean ∣gradient × input∣ (NN) or ∣coefficient∣ (linear) |
| `unit_effects(model)`            | recovered per-unit fixed effects |

---

## Plots & visualisations

| Function | Figure |
|----------|--------|
| `plot_residuals(model)`             | residuals vs fitted, hist, scale-location, sequence |
| `plot_qq(model)`                    | normal Q-Q of residuals |
| `plot_pdp(model, feature)`          | PDP + ICE curves |
| `plot_persistent_filter(...)`       | Fig. 2 of Yang–Zheng–E |
| `plot_training_history(model)`      | NN training loss |
| `plot_partial_derivatives(model)`   | semi-structural analysis (paper 2) |
| `plot_coefficient_stability(df,…)`  | coefficient boxplots across units |
| `plot_heterogeneity(model)`         | per-unit fitted vs actual grid |
| `plot_forecast(model, df_test)`     | OOS forecast paths |
| `plot_importance(series)`           | horizontal bar chart |
| `diagnostic_dashboard(model)`       | 9-panel dashboard summarising everything |

All plots accept ``save="path.png"`` and return the ``matplotlib.Figure``
object so you can further customise it.

---

## Tables

```python
from mlpaneldata.tables import regression_table, summary_table, diagnostic_table

print(regression_table(models, model_names=["Pooled","FE","RE","DNN","Hybrid"]))
print(summary_table(models))
print(diagnostic_table(pre))      # any TestSuite
```

`regression_table` produces a side-by-side coefficient table with
significance stars, standard errors in parentheses, and a footer of fit
statistics — directly copy-pasteable into a paper.

---

## One-shot reports

```python
from mlpaneldata.reports import Report

(Report("Panel-data analysis", outdir="report")
 .header()
 .pretests(df, "y", X)
 .models(models)
 .posttests(models[-1])
 .plots(models[-1])
 .persistent_filter_demo()
 .render())                  # -> report/report.md + report/*.png
```

The Markdown report includes your name and contact (Dr Merwan Roudane,
<merwanroudane920@gmail.com>, https://github.com/merwanroudane/mlpaneldata).

---

## Recommended workflow

```
              ┌──────────────┐
              │   raw data   │
              └──────┬───────┘
                     │
              full_pretest_suite        ← decide FE/RE, CSD, unit roots, linearity
                     │
        ┌────────────┼────────────┐
        ▼            ▼            ▼
   PooledOLS / FE / RE       INNPanel / DNNPanel
        │            │            │
        └────────────┼────────────┘
                     ▼
                HybridPanel
                     │
              full_posttest_suite        ← residuals OK?
                     │
              regression_table          ← publication-quality
              diagnostic_dashboard      ← every diagnostic in one PNG
              partial_derivatives       ← semi-structural analysis
                     │
                  Report.render()
```

A typical research session is < 20 lines of code (see
[examples/04_hybrid.py](examples/04_hybrid.py)).

---

## Full API reference

### `mlpaneldata.data`
```
simulate_panel(n_units, n_periods, n_features, rho_unit, rho_time,
               nonlinear, binary, sigma, seed) -> DataFrame
balance_panel(df, unit, time)                  -> DataFrame
lag_panel(df, cols, lags, unit, time)          -> DataFrame
panel_describe(df, unit, time)                 -> DataFrame
```

### `mlpaneldata.models`
```
PooledOLS, FixedEffects(entity_effects, time_effects), RandomEffects,
Mundlak, FirstDifferences
PersistentChangeFilter(init_k, bound)
INNPanel(lags, reduced_dim, task, lambda_l1, epochs, lr, batch_size, device)
DNNPanel(hidden, idiosyncratic, lambda_idio, epochs, lr, batch_size,
         demean_y, device)
HybridPanel(linear_part, nn_part, linear_kwargs, nn_kwargs)
```

### `mlpaneldata.tests`
```
full_pretest_suite(df, y, X, unit, time, skip)         -> PreTestSuite
full_posttest_suite(model)                              -> PostTestSuite

# individual tests
vif_table, jarque_bera_test, shapiro_test,
pesaran_cd_test, friedman_test, frees_test,
f_test_fixed_effects, breusch_pagan_lm_re, hausman_test,
chow_poolability, breusch_pagan_het, white_het,
wooldridge_serial, ips_test, llc_test, pesaran_cips,
adf_summary, reset_test,
ljung_box, dw_test, het_bp_resid, het_white_resid,
pesaran_cd_resid, diebold_mariano, clark_west, reset_post
```

### `mlpaneldata.diagnostics`
```
partial_derivatives(model, df, eps)
marginal_effects(model, df)
permutation_importance(model, df, metric, n_repeats, random_state)
gradient_importance(model, df)
unit_effects(model)
```

### `mlpaneldata.plots`
```
plot_residuals, plot_qq, plot_pdp, plot_persistent_filter,
plot_training_history, plot_partial_derivatives,
plot_coefficient_stability, plot_heterogeneity, plot_forecast,
plot_importance, diagnostic_dashboard
```

### `mlpaneldata.tables`
```
regression_table(models, model_names, digits, fmt)
summary_table(models, model_names, digits, fmt)
diagnostic_table(suite, fmt)
```

### `mlpaneldata.reports`
```
Report(title, outdir).header()
                     .pretests(df, y, X, unit, time)
                     .models(models)
                     .posttests(model)
                     .plots(model)
                     .persistent_filter_demo()
                     .render()              -> path
```

---

## Examples

The [examples/](examples/) folder contains four runnable scripts:

| File | What it shows |
|------|---------------|
| `01_linear_baseline.py`        | Pooled / FE / RE / Mundlak / FD + full pre-tests |
| `02_dnn_panel.py`              | Deep NN panel + diagnostics + PDP |
| `03_inn_persistent_filter.py`  | Interpretable NN with PCF (binary outcome) |
| `04_hybrid.py`                 | Hybrid linear + NN + Markdown report |

Run any one with:

```bash
python examples/04_hybrid.py
```

---

## FAQ & troubleshooting

**Q. The dependent variable is binary — which model?**
A. Use `INNPanel(task="binary", ...)` or wrap a logit in `HybridPanel` —
the rest of the package handles binary outcomes through pseudo-R²
already.

**Q. My panel is unbalanced.**
A. All linear estimators handle unbalanced panels natively. The
neural networks accept any tabular layout because they index unit IDs
explicitly (`DNNPanel`) or restrict to the last ``s`` lags within each
unit (`INNPanel`).

**Q. Cross-sectional dependence shows up everywhere.**
A. That's expected with macro-style panels. The `HybridPanel` with
`linear_part="within"` typically removes most of it; what's left can be
absorbed into the NN component or addressed with Driscoll–Kraay covariance
(see ``utils._dk_cov`` — coming soon).

**Q. Training is slow.**
A. Pass ``device="cuda"`` to `INNPanel` / `DNNPanel`, lower
``batch_size`` only if memory is tight, and reduce ``epochs`` while
tuning. The full default model on a 1k×30 panel trains in seconds on a
laptop CPU.

**Q. How do I add my own test or plot?**
A. Every test is just a function returning a `TestResult`; every plot
returns a `matplotlib.Figure`. Add them to your own pipeline and pass
fitted models with the standard ``params_ / fitted_ / resid_`` attributes —
you don't need to subclass anything.

---

## References

1. **Yang, Y., Zheng, Z. & E, W.** (2020).
   *Interpretable Neural Networks for Panel Data Analysis in Economics.*
   arXiv:2010.05311.
2. **Chronopoulos, I., Chrysikou, K., Kapetanios, G., Mitchell, J. &
   Raftapostolos, A.** (2023).
   *Deep Neural Network Estimation in Panel Data Models.*
   arXiv:2305.19921.
3. **Farrell, M., Liang, T. & Misra, S.** (2021).
   *Deep Neural Networks for Estimation and Inference.*
   *Econometrica*, 89(1), 181–213.
4. **Mundlak, Y.** (1978). On the pooling of time series and
   cross-section data. *Econometrica*, 46(1), 69–85.
5. **Pesaran, M. H.** (2007). A simple panel unit root test in the
   presence of cross-section dependence. *J. Applied Econometrics*,
   22(2), 265–312.
6. **Pesaran, M. H.** (2015). *Time Series and Panel Data Econometrics.*
   Oxford University Press.

---

## How to cite

```bibtex
@software{Roudane_mlpaneldata_2026,
    author  = {Roudane, Merwan},
    title   = {{mlpaneldata: Hybrid ML / Econometric Panel-Data Library}},
    year    = {2026},
    url     = {https://github.com/merwanroudane/mlpaneldata},
    version = {0.1.0}
}
```

If you use the neural-network components, please also cite the original
papers above.

---

## License

`mlpaneldata` is released under the MIT License — see [LICENSE](LICENSE).

---

> Made by **Dr Merwan Roudane** • <merwanroudane920@gmail.com> •
> <https://github.com/merwanroudane/mlpaneldata>
