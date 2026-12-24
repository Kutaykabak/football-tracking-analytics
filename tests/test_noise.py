import json

import numpy as np
import pandas as pd
import pytest

from src.futbol.noise import NoiseModel, corrupt_frame, fit_noise, near_side_360, sample_errors


def _simulate(n_frames=4000, n_players=8, seed=0):
    rng = np.random.default_rng(seed)
    bias, p_miss = np.array([0.0, 0.5, 1.0]), np.array([0.1, 0.2, 0.4])
    S_sh, S_ind = np.diag([1.0, 4.0]), np.diag([0.25, 1.0])
    rows, frames = [], []
    for f in range(n_frames):
        sh = rng.multivariate_normal([0, 0], S_sh)
        for _ in range(n_players):
            depth = rng.uniform(0, 68)
            b = int(np.searchsorted([0, 20, 40], depth, side="right") - 1)
            if rng.random() < p_miss[b]:
                rows.append({"clip": f"c{f % 40}", "frame": f, "matched": False, "e_along": np.nan, "e_depth": np.nan,
                             "depth": depth, "depth_bin": b, "team_ok": np.nan})
                continue
            e = sh + rng.multivariate_normal([0, 0], S_ind) + [0, bias[b]]
            rows.append({"clip": f"c{f % 40}", "frame": f, "matched": True, "e_along": e[0], "e_depth": e[1],
                         "depth": depth, "depth_bin": b, "team_ok": bool(rng.random() > 0.1)})
        frames.append({"clip": f"c{f % 40}", "frame": f, "calib_ok": True})
    return pd.DataFrame(rows), pd.DataFrame(frames)


def test_fit_noise_recovers_components():
    m = fit_noise(*_simulate())
    assert m.depth_bias == pytest.approx([0.0, 0.5, 1.0], abs=0.15)
    assert m.p_miss == pytest.approx([0.1, 0.2, 0.4], rel=0.15)
    assert np.diag(m.cov_shared) == pytest.approx([1.0, 4.0], rel=0.15)
    for b in range(3):
        assert np.diag(m.cov_ind[b]) == pytest.approx([0.25, 1.0], rel=0.15)
    assert m.p_flip == pytest.approx(0.1, abs=0.02)
    again = NoiseModel.from_json(json.loads(json.dumps(m.to_json())))
    assert np.allclose(again.cov_ind, m.cov_ind) and again.p_flip == m.p_flip


def test_near_side_from_trapezoid():
    va = [50, 0, 70, 0, 100, 80, 20, 80, 50, 0]
    assert near_side_360(va, np.random.default_rng(0)) == (-1, False)
    flipped = [50, 80, 70, 80, 100, 0, 20, 0, 50, 80]
    assert near_side_360(flipped, np.random.default_rng(0)) == (1, False)


def test_near_side_fallback():
    a = near_side_360(None, np.random.default_rng(3))
    b = near_side_360(None, np.random.default_rng(3))
    assert a == b and a[1] is True and a[0] in (-1, 1)
    square = [0, 0, 60, 0, 60, 80, 0, 80, 0, 0]
    assert near_side_360(square, np.random.default_rng(0))[1] is True


def _frame(players):
    return {"event_uuid": "e", "visible_area": [50, 0, 70, 0, 100, 80, 20, 80, 50, 0],
            "freeze_frame": [{"teammate": t, "actor": a, "keeper": k, "location": [x, y]} for t, a, k, x, y in players]}


def _model(**kw):
    base = dict(depth_bias=np.zeros(3), cov_ind=np.zeros((3, 2, 2)), cov_shared=np.zeros((2, 2)),
                p_miss=np.zeros(3), p_flip=0.0)
    base.update(kw)
    return NoiseModel(**base)


def test_corrupt_keeps_actor():
    f = _frame([(True, True, False, 60, 40), (True, False, False, 70, 30), (False, False, True, 115, 40)])
    before = json.dumps(f)
    m = _model(cov_ind=np.tile(np.eye(2) * 25, (3, 1, 1)), p_miss=np.full(3, 0.5), p_flip=0.5)
    for s in range(20):
        out = corrupt_frame(f, m, np.random.default_rng(s))
        actors = [p for p in out["freeze_frame"] if p["actor"]]
        assert len(actors) == 1 and actors[0]["location"] == [60, 40] and actors[0]["teammate"]
    assert json.dumps(f) == before


def test_corrupt_only_actor_frame():
    f = _frame([(True, True, False, 60, 40)])
    out = corrupt_frame(f, _model(p_miss=np.ones(3)), np.random.default_rng(0))
    assert out["freeze_frame"] == f["freeze_frame"]


def test_corrupt_zero_noise_identity():
    f = _frame([(True, True, False, 60, 40), (True, False, False, 70, 30), (False, False, False, 80, 50)])
    out = corrupt_frame(f, _model(), np.random.default_rng(0))
    assert np.allclose([p["location"] for p in out["freeze_frame"]], [p["location"] for p in f["freeze_frame"]])


def test_corrupt_stays_on_pitch():
    f = _frame([(True, True, False, 60, 40)] + [(False, False, False, 2, 78)] * 30)
    m = _model(cov_shared=np.eye(2) * 400, cov_ind=np.tile(np.eye(2) * 400, (3, 1, 1)))
    out = corrupt_frame(f, m, np.random.default_rng(1))
    xy = np.array([p["location"] for p in out["freeze_frame"]])
    assert (xy[:, 0] >= 0).all() and (xy[:, 0] <= 120).all() and (xy[:, 1] >= 0).all() and (xy[:, 1] <= 80).all()


def test_keeper_team_never_flipped():
    f = _frame([(True, True, False, 60, 40), (True, False, False, 70, 30), (False, False, True, 115, 40)])
    out = corrupt_frame(f, _model(p_flip=1.0), np.random.default_rng(0))
    by_loc = {tuple(p["location"]): p for p in out["freeze_frame"]}
    assert by_loc[(70, 30)]["teammate"] is False
    assert by_loc[(115, 40)]["teammate"] is False and by_loc[(115, 40)]["keeper"]


def test_depth_bias_moves_away_from_near_side():
    f = _frame([(True, True, False, 60, 40), (False, False, False, 70, 30)])
    out = corrupt_frame(f, _model(depth_bias=np.full(3, 6.8)), np.random.default_rng(0))
    y = [p["location"][1] for p in out["freeze_frame"] if not p["actor"]][0]
    assert y == pytest.approx(38.0)  # yakın kenar y = 0, 6,8 m = 8 yarda uzağa


def test_fit_noise_excludes_failed_calibration_frames():
    errs, frames = _simulate(n_frames=600, seed=1)
    failed = frames.frame < 200
    frames.loc[failed, "calib_ok"] = False
    bad = errs.frame < 200
    errs.loc[bad, ["matched", "e_along", "e_depth", "team_ok"]] = [False, np.nan, np.nan, np.nan]
    m = fit_noise(errs, frames)
    assert m.p_miss == pytest.approx([0.1, 0.2, 0.4], abs=0.06)


def _heavy(n_frames=3000, n_players=8, seed=4):
    """Ağır kuyruklu hata: karelerin %15'inde homografi bozuk (büyük ortak kayma), bireysel hata t(3)."""
    rng = np.random.default_rng(seed)
    rows, frames = [], []
    for f in range(n_frames):
        sh = rng.normal(0, 6.0, 2) if rng.random() < 0.15 else rng.normal(0, 0.3, 2)
        for _ in range(n_players):
            b = int(rng.integers(3))
            e = sh + 0.4 * rng.standard_t(3, 2) + [0, 0.5 * b]
            rows.append({"clip": f"c{f % 40}", "frame": f, "matched": True, "e_along": e[0], "e_depth": e[1],
                         "depth": 10.0 + 20 * b, "depth_bin": b, "team_ok": True})
        frames.append({"clip": f"c{f % 40}", "frame": f, "calib_ok": True})
    return pd.DataFrame(rows), pd.DataFrame(frames)


def test_noise_model_reproduces_heavy_tailed_quantiles():
    errs, frames = _heavy()
    m = fit_noise(errs, frames)
    rng = np.random.default_rng(0)
    bins = errs.groupby("frame").depth_bin.apply(np.array).to_list()
    sim = np.concatenate([sample_errors(m, b, rng) for b in bins])
    r_data, r_sim = np.hypot(errs.e_along, errs.e_depth), np.hypot(sim[:, 0], sim[:, 1])
    for q in (0.5, 0.9):
        assert np.quantile(r_sim, q) == pytest.approx(np.quantile(r_data, q), rel=0.15), q


def test_empirical_pools_survive_json():
    m = fit_noise(*_heavy(n_frames=200))
    again = NoiseModel.from_json(json.loads(json.dumps(m.to_json())))
    a = sample_errors(m, np.array([0, 1, 2]), np.random.default_rng(1))
    b = sample_errors(again, np.array([0, 1, 2]), np.random.default_rng(1))
    assert np.allclose(a, b, atol=1e-3)  # havuzlar 0,1 mm hassasiyetle saklanıyor


def _coupled(n_frames=3000, n_players=8, seed=5):
    """Bozuk karelerde hem ortak kayma hem bireysel yayılım büyük, iyi karelerde ikisi de küçük."""
    rng = np.random.default_rng(seed)
    rows, frames = [], []
    for f in range(n_frames):
        bad = rng.random() < 0.2
        sh, sd = (rng.normal(0, 5.0, 2), 3.0) if bad else (rng.normal(0, 0.1, 2), 0.15)
        for _ in range(n_players):
            b = int(rng.integers(3))
            e = sh + rng.normal(0, sd, 2)
            rows.append({"clip": f"c{f % 40}", "frame": f, "matched": True, "e_along": e[0], "e_depth": e[1],
                         "depth": 10.0 + 20 * b, "depth_bin": b, "team_ok": True})
        frames.append({"clip": f"c{f % 40}", "frame": f, "calib_ok": True})
    return pd.DataFrame(rows), pd.DataFrame(frames)


def test_noise_model_keeps_frame_quality_together():
    errs, frames = _coupled()
    m = fit_noise(errs, frames)
    rng = np.random.default_rng(0)
    bins = errs.groupby("frame").depth_bin.apply(np.array).to_list()
    sim = np.concatenate([sample_errors(m, b, rng) for b in bins])
    r_data, r_sim = np.hypot(errs.e_along, errs.e_depth), np.hypot(sim[:, 0], sim[:, 1])
    for q in (0.25, 0.5, 0.9):
        assert np.quantile(r_sim, q) == pytest.approx(np.quantile(r_data, q), rel=0.15), q

