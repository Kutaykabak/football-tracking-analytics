import numpy as np
import pandas as pd
import pytest

from src.futbol.evaluate import calibration_table, cv_scores, metrics, paired_bootstrap, split_by_match


def test_split_by_match_no_leak():
    df = pd.DataFrame({"match_id": np.repeat(np.arange(10), 5)})
    tr, te = split_by_match(df, 0.2, 2026)
    assert set(df.match_id[tr]).isdisjoint(df.match_id[te]) and len(set(df.match_id[te])) == 2
    assert len(tr) + len(te) == 50


def test_metrics_constant_half():
    y = np.array([0, 1, 1, 0])
    m = metrics(y, np.array([0.5] * 4))
    assert m["log_loss"] == pytest.approx(np.log(2)) and m["brier"] == pytest.approx(0.25)
    assert m["auc"] == pytest.approx(0.5)


def test_paired_bootstrap_identical_models_zero():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    p = rng.uniform(.1, .9, 200)
    r = paired_bootstrap(y, p, p, np.repeat(np.arange(20), 10))
    assert r["diff"] == 0 and r["lo"] == 0 and r["hi"] == 0


def test_paired_bootstrap_better_model_negative():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 400)
    good = np.where(y == 1, 0.8, 0.2)
    r = paired_bootstrap(y, good, np.full(400, 0.5), np.repeat(np.arange(40), 10))
    assert r["hi"] < 0


def test_calibration_table_bins():
    y = np.array([0, 0, 1, 1])
    t = calibration_table(y, np.array([0.1, 0.1, 0.9, 0.9]), n_bins=10)
    assert t["n"].sum() == 4 and t["y_mean"].tolist() == [0.0, 1.0]


def test_cv_scores_shape():
    rng = np.random.default_rng(2)
    n = 300
    df = pd.DataFrame({
        "match_id": np.repeat(np.arange(10), 30), "length": rng.uniform(5, 40, n),
        "x": rng.uniform(0, 120, n), "end_x": rng.uniform(0, 120, n), "end_y": rng.uniform(0, 80, n),
        "nearest_opp_line": rng.uniform(0, 20, n), "opp_in_lane": rng.integers(0, 3, n),
        "n_visible_opp": rng.integers(0, 10, n), "n_visible_team": rng.integers(0, 10, n),
        "visible_area": rng.uniform(1000, 4000, n), "pc_end": rng.uniform(0, 1, n), "under_pressure": rng.integers(0, 2, n).astype(bool),
        "height": rng.choice(["Ground Pass", "Low Pass", "High Pass"], n),
        "body_part": rng.choice(["Foot", "Head", "Other"], n), "success": rng.integers(0, 2, n),
    })
    cv = cv_scores(df, n_splits=5)
    assert len(cv) == 15 and set(cv["model"]) == {"null", "logistic", "hgb"}


def test_oof_hgb_predicts_every_row_without_own_match():
    from src.futbol.evaluate import oof_hgb
    rng = np.random.default_rng(3)
    n = 300
    df = pd.DataFrame({
        "match_id": np.repeat(np.arange(10), 30), "length": rng.uniform(5, 40, n),
        "x": rng.uniform(0, 120, n), "end_x": rng.uniform(0, 120, n), "end_y": rng.uniform(0, 80, n),
        "nearest_opp_line": rng.uniform(0, 20, n), "opp_in_lane": rng.integers(0, 3, n),
        "n_visible_opp": rng.integers(0, 10, n), "n_visible_team": rng.integers(0, 10, n),
        "visible_area": rng.uniform(1000, 4000, n), "pc_end": rng.uniform(0, 1, n), "under_pressure": rng.integers(0, 2, n).astype(bool),
        "height": rng.choice(["Ground Pass", "Low Pass", "High Pass"], n),
        "body_part": rng.choice(["Foot", "Head", "Other"], n), "success": rng.integers(0, 2, n),
    })
    # a match whose label is constant 1 must not leak into its own predictions
    df.loc[df.match_id == 0, "success"] = 1
    p = oof_hgb(df, n_splits=5)
    assert p.shape == (n,) and ((p > 0) & (p < 1)).all()
    assert p[df.match_id.to_numpy() == 0].mean() < 0.95


def test_predict_all_drop_columns():
    from src.futbol.evaluate import _predict_all
    rng = np.random.default_rng(4)
    n = 200
    df = pd.DataFrame({
        "length": rng.uniform(5, 40, n), "x": rng.uniform(0, 120, n), "end_x": rng.uniform(0, 120, n),
        "end_y": rng.uniform(0, 80, n), "nearest_opp_line": rng.uniform(0, 20, n), "opp_in_lane": rng.integers(0, 3, n),
        "n_visible_opp": rng.integers(0, 10, n), "n_visible_team": rng.integers(0, 10, n),
        "visible_area": rng.uniform(1000, 4000, n), "pc_end": rng.uniform(0, 1, n),
        "under_pressure": rng.integers(0, 2, n).astype(bool), "height": "Ground Pass", "body_part": "Foot",
    })
    df["success"] = (df.pc_end > 0.5).astype(int)
    full = _predict_all(df.iloc[:150], df.iloc[150:])
    nopc = _predict_all(df.iloc[:150], df.iloc[150:], drop=("pc_end",))
    y = df.success.iloc[150:].to_numpy()
    acc = lambda p: ((p > 0.5) == y).mean()
    assert acc(full["logistic"]) > 0.9 and acc(nopc["logistic"]) < 0.75
