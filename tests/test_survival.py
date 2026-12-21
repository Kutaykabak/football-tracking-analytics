import numpy as np
import pandas as pd
import pytest

from src.futbol.survival import kaplan_meier, person_period, regain_within


def test_kaplan_meier_textbook():
    T = np.array([1, 2, 2, 3, 4.])
    E = np.array([1, 1, 0, 1, 0])
    S = kaplan_meier(T, E, np.array([0, 1, 2, 3, 4.]))
    np.testing.assert_allclose(S, [1, 0.8, 0.6, 0.3, 0.3])


def test_kaplan_meier_no_events_stays_one():
    S = kaplan_meier(np.array([1., 2.]), np.array([0, 0]), np.array([0, 5.]))
    np.testing.assert_allclose(S, [1, 1])


def test_regain_within_counts_censored_as_no():
    df = pd.DataFrame({"T": [2, 4, 6, 3.], "event": [1, 0, 1, 1]})
    assert regain_within(df, 5) == 0.5


def test_person_period_rows_and_labels():
    df = pd.DataFrame({"T": [2.5, 1.0, 0.0], "event": [1, 0, 1], "team": ["A", "B", "C"]})
    pp = person_period(df)
    assert pp.groupby("loss_id").size().tolist() == [3, 1, 1]
    assert pp.groupby("loss_id")["y"].sum().tolist() == [1, 0, 1]
    assert pp[pp.loss_id == 0]["y"].tolist() == [0, 0, 1]
    assert pp[pp.loss_id == 0]["bin"].tolist() == [0, 1, 2]
    assert (pp.team.groupby(pp.loss_id).first().tolist()) == ["A", "B", "C"]


def test_censored_rows_only_cover_full_seconds_survived():
    pp = person_period(pd.DataFrame({"T": [0.4, 2.5, 0.0], "event": [0, 0, 1]}))
    assert pp.groupby("loss_id").size().to_dict() == {1: 2, 2: 1}   # T=0,4 sansürlü -> satır yok
    assert pp.y.sum() == 1


def test_loser_restart_as_regain():
    from src.futbol.survival import loser_restart_as_regain
    df = pd.DataFrame({"T": [3.0, 4.0, 5.0], "event": [0, 0, 1], "censor": ["stoppage", "stoppage", "regain"],
                       "restart_by": ["loser", "winner", None]})
    out = loser_restart_as_regain(df)
    assert out.event.tolist() == [1, 0, 1] and out.censor.tolist()[0] == "regain_restart"
    assert df.event.tolist() == [0, 0, 1]   # girdi değişmiyor


def test_person_period_horizon_censored_has_twenty_bins():
    pp = person_period(pd.DataFrame({"T": [20.0], "event": [0]}))
    assert len(pp) == 20 and pp.y.sum() == 0 and pp.bin.max() == 19


@pytest.fixture(scope="module")
def synthetic_hazard():
    from src.futbol.survival import fit_hazard
    rng = np.random.default_rng(2026)
    n = 1500
    team = rng.integers(0, 2, n)                    # 0 = A (h 0.30), 1 = B (h 0.10)
    h = np.where(team == 0, 0.30, 0.10)
    T = rng.geometric(h).astype(float)
    E = (T <= 20).astype(int)
    T = np.minimum(T, 20.0)
    df = pd.DataFrame({"T": T, "event": E, "team": team, "esc": rng.integers(0, 2, n)})
    pp = person_period(df)
    X = np.zeros((len(pp), 1))
    idata = fit_hazard(X, pp.bin.to_numpy(), pp.team.to_numpy(), pp.esc.to_numpy(), pp.y.to_numpy(),
                       draws=300, tune=300, chains=2)
    return idata, X


@pytest.mark.slow
def test_hazard_recovers_team_difference(synthetic_hazard):
    from src.futbol.survival import team_table
    idata, _ = synthetic_hazard
    t = team_table(idata, pd.Index(["A", "B"]), "press").set_index("team")
    assert list(t.columns) == ["mean", "hdi_low", "hdi_high"]
    assert t.loc["A", "mean"] > t.loc["B", "mean"]


@pytest.mark.slow
def test_predict_hazard_unseen_team_zero_effect(synthetic_hazard):
    from src.futbol.survival import predict_hazard
    idata, X = synthetic_hazard
    h = predict_hazard(idata, np.zeros((1, X.shape[1])), np.array([0]), np.array([-1]), np.array([-1]))
    g0 = idata["posterior"]["gamma"].values[..., 0].ravel()
    assert h[0] == pytest.approx(np.mean(1 / (1 + np.exp(-g0))), abs=0.02)


def test_hazard_design_has_pc_near():
    from src.futbol.survival import HAZARD_FEATURES, hazard_design
    df = pd.DataFrame({"x": [10.0], "y": [50.0], "own_near": [1], "opp_near": [2], "score_diff": [0], "minute": [30],
                       "pc_near": [0.4]})
    X = hazard_design(df)
    assert HAZARD_FEATURES[-1] == "pc_near" and X.loc[0, "pc_near"] == 0.4 and X.loc[0, "y_abs"] == 10.0
