import numpy as np
import pandas as pd
import pytest

from src.futbol.geometry import pass_geometry
from src.futbol.noise import NoiseModel
from src.futbol.propagate import GEOM_COLS, above_expected, noisy_features, ranking_change


def _frame(uuid, others):
    ff = [{"teammate": True, "actor": True, "keeper": False, "location": [50, 40]}]
    ff += [{"teammate": t, "actor": False, "keeper": False, "location": [x, y]} for t, x, y in others]
    return {"event_uuid": uuid, "visible_area": [30, 0, 70, 0, 100, 80, 0, 80, 30, 0], "freeze_frame": ff}


ZERO = NoiseModel(depth_bias=np.zeros(3), cov_ind=np.zeros((3, 2, 2)), cov_shared=np.zeros((2, 2)),
                  p_miss=np.zeros(3), p_flip=0.0)


def _passes():
    frames = {"a": _frame("a", [(True, 70, 40), (False, 60, 45)]), "b": _frame("b", [(False, 55, 38)])}
    rows = []
    for eid, end in (("a", (70, 40)), ("b", (65, 30))):
        rows.append({"event_id": eid, "x": 50.0, "y": 40.0, "end_x": float(end[0]), "end_y": float(end[1]),
                     "success": 1, **pass_geometry(frames[eid], (50, 40), end)})
    return pd.DataFrame(rows), frames


def test_noisy_features_zero_noise_equal():
    df, frames = _passes()
    out = noisy_features(df, frames, ZERO, np.random.default_rng(0))
    pd.testing.assert_frame_equal(out[GEOM_COLS], df[GEOM_COLS], check_dtype=False)
    assert list(out.columns) == list(df.columns)


def test_noisy_features_change_with_noise():
    df, frames = _passes()
    big = NoiseModel(depth_bias=np.zeros(3), cov_ind=np.tile(np.eye(2) * 25, (3, 1, 1)), cov_shared=np.zeros((2, 2)),
                     p_miss=np.zeros(3), p_flip=0.0)
    out = noisy_features(df, frames, big, np.random.default_rng(0))
    assert not np.allclose(out.nearest_opp_line, df.nearest_opp_line)


def test_above_expected_min_passes():
    df = pd.DataFrame({"player_id": [1] * 200 + [2] * 199, "success": [1] * 200 + [0] * 199})
    s = above_expected(df, np.full(len(df), 0.8))
    assert list(s.index) == [1] and s.loc[1] == pytest.approx(0.2)


def test_ranking_change_identity():
    s = pd.Series(np.arange(30, dtype=float), index=[f"p{i}" for i in range(30)])
    r = ranking_change(s, s)
    assert r["spearman"] == pytest.approx(1.0) and r["top_overlap"] == pytest.approx(1.0)
    r = ranking_change(s, -s, top=10)
    assert r["spearman"] == pytest.approx(-1.0) and r["top_overlap"] == 0.0
