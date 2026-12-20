import numpy as np
import pandas as pd
import pytest

from src.futbol.bayes_pass import fit_hierarchical, index_groups, player_effects, predict_proba


def test_index_groups_unseen_is_minus_one():
    assert index_groups(pd.Series(["a", "b"]), pd.Series(["b", "c"])).tolist() == [1, -1]


@pytest.fixture(scope="module")
def synthetic_fit():
    rng = np.random.default_rng(2026)
    n = 3000
    X = rng.normal(size=(n, 1))
    pl = rng.integers(0, 30, n)
    tm = pl % 5
    y = rng.binomial(1, 1 / (1 + np.exp(-(1.0 + 1.5 * X[:, 0]))))
    return fit_hierarchical(X, y, pl, tm, draws=300, tune=300)


@pytest.mark.slow
def test_recovers_slope_on_synthetic(synthetic_fit):
    assert abs(float(synthetic_fit.posterior["beta"].mean()) - 1.5) < 0.2


@pytest.mark.slow
def test_predict_unseen_player_uses_zero_effect(synthetic_fit):
    p = predict_proba(synthetic_fit, np.array([[0.0]]), np.array([-1]), np.array([-1]), n_draws=200)
    a = synthetic_fit.posterior["alpha"].values.ravel()
    assert p[0] == pytest.approx(np.mean(1 / (1 + np.exp(-a))), abs=0.02)


@pytest.mark.slow
def test_player_effects_table(synthetic_fit):
    t = player_effects(synthetic_fit, pd.Index([f"p{i}" for i in range(30)]))
    assert list(t.columns) == ["player", "mean", "hdi_low", "hdi_high"] and len(t) == 30
    assert (t.hdi_low <= t["mean"]).all() and (t["mean"] <= t.hdi_high).all()


@pytest.mark.slow
def test_coef_table(synthetic_fit):
    from src.futbol.bayes_pass import coef_table
    t = coef_table(synthetic_fit, ["slope"])
    assert list(t.columns) == ["name", "mean", "hdi_low", "hdi_high"]
    m = float(synthetic_fit.posterior["beta"].mean())
    assert t.loc[0, "mean"] == pytest.approx(m)
    assert t.loc[0, "hdi_low"] < m < t.loc[0, "hdi_high"]


@pytest.mark.slow
def test_idata_roundtrips_to_netcdf(synthetic_fit, tmp_path):
    import arviz as az
    synthetic_fit.to_netcdf(tmp_path / "m.nc")
    back = az.from_netcdf(tmp_path / "m.nc")
    assert float(back["posterior"]["alpha"].mean()) == pytest.approx(float(synthetic_fit["posterior"]["alpha"].mean()))
