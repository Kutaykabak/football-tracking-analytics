import json

import numpy as np
import pytest

from src.futbol.noise import NoiseModel
from src.futbol.site_data import noise_pool, site_frame


def _frame():
    return {"event_uuid": "e", "visible_area": [50, 0, 70, 0, 100, 80, 20, 80, 50, 0],
            "freeze_frame": [{"teammate": True, "actor": True, "keeper": False, "location": [60, 40]},
                             {"teammate": True, "actor": False, "keeper": False, "location": [72, 20]},
                             {"teammate": False, "actor": False, "keeper": True, "location": [118, 40]}]}


def test_site_frame_converts_to_metres_and_marks_roles():
    f = site_frame(_frame(), start=(60, 40), end=(90, 30))
    p = f["players"]
    assert p[0] == {"x": pytest.approx(52.5), "y": pytest.approx(34.0), "att": True, "gk": False, "actor": True}
    assert p[2]["att"] is False and p[2]["gk"] is True
    assert f["ball"] == pytest.approx([52.5, 34.0]) and f["end"] == pytest.approx([78.75, 25.5])
    assert f["near"] == -1  # görünür alan y = 0'da dar: yakın kenar y = 0
    assert len(f["visible"]) == 5 and f["visible"][2] == pytest.approx([87.5, 68.0])
    json.dumps(f)


def _model():
    return NoiseModel(depth_bias=np.array([1.0, 0.0, -1.0]), cov_ind=np.zeros((3, 2, 2)), cov_shared=np.zeros((2, 2)),
                      p_miss=np.array([0.1, 0.2, 0.3]), p_flip=0.02,
                      shared_pool=np.array([[0.1, 0.2], [5.0, -4.0], [0.0, 0.0]]),
                      dev_pool=np.array([[1, 1], [2, 2], [3, 3], [4, 4]], float),
                      dev_frame=np.array([0, 0, 1, 2]), dev_bin=np.array([0, 1, 2, 0]))


def test_noise_pool_keeps_frames_together():
    pool = noise_pool(_model(), n_frames=2, rng=np.random.default_rng(0))
    assert len(pool["frames"]) == 2
    for fr in pool["frames"]:
        k = [i for i, s in enumerate(_model().shared_pool.tolist()) if s == pytest.approx(fr["shared"])][0]
        expected = sorted(tuple(r) for r in np.c_[_model().dev_pool, _model().dev_bin][_model().dev_frame == k])
        assert sorted(tuple(r) for r in fr["devs"]) == expected
    assert pool["bias"] == [1.0, 0.0, -1.0] and pool["p_flip"] == 0.02 and pool["bins"] == [0.0, 20.0, 40.0]
    json.dumps(pool)


def test_nicknames_prefers_nickname_and_falls_back_to_name():
    from src.futbol.site_data import nicknames

    lineups = [[{"team_name": "Spain", "lineup": [
        {"player_name": "Pedro González López", "player_nickname": "Pedri"},
        {"player_name": "Aymeric Laporte", "player_nickname": None}]}]]
    assert nicknames(lineups) == {"Pedro González López": "Pedri", "Aymeric Laporte": "Aymeric Laporte"}


def test_encode_grid_roundtrip():
    import base64

    from src.futbol.site_data import encode_grid

    v = np.array([0.0, 0.25, 0.5, 1.0, 1.2, -0.1])
    raw = np.frombuffer(base64.b64decode(encode_grid(v)), np.uint8)
    assert raw.tolist() == [0, 64, 128, 255, 255, 0]


def _track(n=40):
    import pandas as pd

    t = np.arange(n)
    return pd.DataFrame({"period": 1, "time": t / 25,
                         "H_1_x": 50 + 0.1 * t, "H_1_y": 30.0, "H_1_vx": 2.5, "H_1_vy": 0.0,
                         "H_2_x": 5.0, "H_2_y": 34.0, "H_2_vx": 0.0, "H_2_vy": 0.0,
                         "A_1_x": 70.0, "A_1_y": 40.0, "A_1_vx": 0.0, "A_1_vy": 0.0,
                         "A_2_x": np.nan, "A_2_y": np.nan, "A_2_vx": np.nan, "A_2_vy": np.nan,
                         "ball_x": 50 + 0.1 * t, "ball_y": 30.0}, index=pd.Index(1000 + t, name="frame"))


def test_metrica_clip_samples_frames_and_mirrors():
    from src.futbol.site_data import metrica_clip

    tr = _track()
    clip = metrica_clip(tr, shot_frame=1030, team="H", keepers={"H": "H_2", "A": "A_1"}, direction=1,
                        before_s=1.0, after_s=0.2, step=5, nx=7, ny=5)
    assert [f["t"] for f in clip["frames"]] == pytest.approx([-1.0, -0.8, -0.6, -0.4, -0.2, 0.0, 0.2])
    f0 = clip["frames"][0]
    assert len(f0["p"]) == 3  # NaN oyuncu yok
    assert f0["p"][0] == [pytest.approx(50.5), pytest.approx(30.0), 1, 0]
    assert f0["p"][1][3] == 1  # kaleci
    assert len(clip["pc_vel"]) == len(clip["pc_novel"]) and clip["grid"] == [7, 5]
    m = metrica_clip(tr, shot_frame=1030, team="H", keepers={"H": "H_2", "A": "A_1"}, direction=-1,
                     before_s=1.0, after_s=0.2, step=5, nx=7, ny=5)
    assert m["frames"][0]["p"][0][:2] == [pytest.approx(105 - 50.5), pytest.approx(68 - 30.0)]
