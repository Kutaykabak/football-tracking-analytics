import numpy as np
import pandas as pd
import pytest

from src.futbol.kinematics import add_velocities, attack_direction, goalkeepers, player_ids


def _track(xs, periods, ys=None, name="H_7"):
    n = len(xs)
    ys = np.full(n, 30.0) if ys is None else ys
    return pd.DataFrame({"period": periods, "time": np.arange(n) * 0.04, f"{name}_x": xs, f"{name}_y": ys,
                         "ball_x": np.full(n, 50.0), "ball_y": np.full(n, 30.0)},
                        index=pd.Index(np.arange(1, n + 1), name="frame"))


def test_player_ids():
    tr = _track(np.zeros(3), [1, 1, 1])
    tr["A_9_x"], tr["A_9_y"] = 1.0, 1.0
    assert player_ids(tr, "H") == ["H_7"] and player_ids(tr, "A") == ["A_9"]


def test_constant_speed():
    tr = add_velocities(_track(np.arange(40, dtype=float) * 0.2, [1] * 40))
    assert tr["H_7_vx"].iloc[5:-5].to_numpy() == pytest.approx(5.0, abs=1e-6)
    assert tr["H_7_vy"].iloc[5:-5].to_numpy() == pytest.approx(0.0, abs=1e-6)


def test_no_jump_across_periods():
    # 0,3 m'lik sıçrama devreler arasında: devre içinde hesaplanırsa hız hep 0, sınırın (12) altında kaldığı için
    # yanlış hesap 7,5 m/s verirdi.
    xs = np.r_[np.zeros(20), np.full(20, 0.3)]
    tr = add_velocities(_track(xs, [1] * 20 + [2] * 20))
    v = np.hypot(tr["H_7_vx"], tr["H_7_vy"])
    assert v.dropna().max() < 1e-6


def test_absent_player_nan():
    xs = np.r_[np.full(10, np.nan), np.arange(30, dtype=float) * 0.2]
    tr = add_velocities(_track(xs, [1] * 40))
    assert tr["H_7_vx"].iloc[:10].isna().all()
    assert np.isfinite(tr["H_7_vx"].iloc[15:35]).all()


def test_keeper_and_direction():
    n = 6
    tr = pd.DataFrame({"period": [1, 1, 1, 2, 2, 2], "time": np.arange(n) * 0.04,
                       "H_1_x": [2, 2, 2, 103, 103, 103], "H_1_y": 34.0,
                       "H_5_x": 40.0, "H_5_y": 30.0,
                       "A_9_x": [103, 103, 103, 2, 2, 2], "A_9_y": 34.0,
                       "A_4_x": 60.0, "A_4_y": 30.0, "ball_x": 52.5, "ball_y": 34.0},
                      index=pd.Index(np.arange(1, n + 1), name="frame"))
    assert goalkeepers(tr) == {"H": "H_1", "A": "A_9"}
    assert attack_direction(tr, "H", 1) == 1 and attack_direction(tr, "A", 1) == -1
    assert attack_direction(tr, "H", 2) == -1 and attack_direction(tr, "A", 2) == 1
