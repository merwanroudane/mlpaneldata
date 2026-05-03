"""Quick smoke test — run with pytest."""
import numpy as np
from mlpaneldata.data    import simulate_panel
from mlpaneldata.models  import (PooledOLS, FixedEffects, RandomEffects,
                                 Mundlak, FirstDifferences, DNNPanel,
                                 INNPanel, HybridPanel)
from mlpaneldata.tests   import full_pretest_suite, full_posttest_suite
from mlpaneldata.tables  import regression_table


def _df():
    return simulate_panel(n_units=10, n_periods=15, n_features=3,
                          nonlinear=True, seed=0)


def test_linear_models():
    df = _df()
    for cls in (PooledOLS, FixedEffects, RandomEffects, Mundlak, FirstDifferences):
        m = cls().fit(df, y="y", X=["x1","x2","x3"])
        assert m.r2_ is not None


def test_pretests():
    df = _df()
    s = full_pretest_suite(df, y="y", X=["x1","x2","x3"])
    assert len(s.results) >= 5


def test_dnn():
    df = _df()
    m = DNNPanel(hidden=(8,), epochs=10).fit(df, y="y", X=["x1","x2","x3"])
    assert m.fitted_.shape[0] == len(df)


def test_inn():
    df = _df()
    m = INNPanel(lags=3, reduced_dim=4, epochs=5).fit(
        df, y=("y" if "y" in df.columns else "y"),
        X=["x1","x2","x3"])
    assert m.fitted_.size > 0


def test_hybrid():
    df = _df()
    m = HybridPanel(linear_part="within", nn_part="dnn_panel",
                    nn_kwargs=dict(hidden=(8,), epochs=10)).fit(
        df, y="y", X=["x1","x2","x3"])
    assert m.fitted_ is not None


def test_table():
    df = _df()
    m1 = PooledOLS().fit(df, y="y", X=["x1","x2","x3"])
    m2 = FixedEffects().fit(df, y="y", X=["x1","x2","x3"])
    s  = regression_table([m1, m2])
    assert "Pooled OLS" in s
