from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.futbol.metrica import read_events_csv
from src.futbol.pc_eval import compare, pass_attempts, pc_versions, visible_x_extent, window_mask

FIX = Path(__file__).parent / "fixtures"


def test_pass_attempts_rules():
    pa = pass_attempts(read_events_csv(FIX / "metrica_events.csv"))
    assert list(pa.columns) == ["period", "frame", "team", "passer", "x0", "y0", "x1", "y1", "success", "possession"]
    assert list(pa.frame) == [3, 346, 500]          # duran top pası (1), THEFT (400) ve CLEARANCE (450) dışarıda
    assert list(pa.success) == [1, 0, 1]
    assert list(pa.passer) == ["21", "17", "3"]
    assert pa.possession.iloc[0] == pa.possession.iloc[1] < pa.possession.iloc[2]


def test_visible_x_extent():
    frames = [{"visible_area": [0, 0, 60, 0, 60, 80, 0, 80, 0, 0]}, {"visible_area": [10, 0, 130, 0, 10, 80]}]
    assert visible_x_extent(frames) == pytest.approx([60 * 105 / 120, 120 * 105 / 120])


def test_window_mask_shifts_inside_pitch():
    xy = np.array([[0.0, 10], [39.0, 10], [41.0, 10], [np.nan, np.nan]])
    assert list(window_mask(xy, ball_x=2.0, extent=40.0)) == [True, True, False, False]
    assert list(window_mask(np.array([[104.0, 1], [60.0, 1]]), ball_x=103.0, extent=40.0)) == [True, False]


def _scene(ball=(50.0, 34.0)):
    tr = pd.DataFrame({"period": [1], "time": [0.0], "ball_x": [ball[0]], "ball_y": [ball[1]],
                       "H_1_x": [5.0], "H_1_y": [34.0], "H_7_x": [50.0], "H_7_y": [34.0],
                       "H_9_x": [70.0], "H_9_y": [34.0], "A_1_x": [100.0], "A_1_y": [34.0],
                       "A_4_x": [72.0], "A_4_y": [50.0], "A_5_x": [75.0], "A_5_y": [20.0]},
                      index=pd.Index([10], name="frame"))
    for c in [c for c in tr.columns if c[:2] in ("H_", "A_")]:
        tr[c[:-2] + "_v" + c[-1]] = 0.0
    tr["H_9_vx"] = 5.0
    return tr


ROW = pd.Series({"period": 1, "frame": 10, "team": "H", "passer": "7", "x0": 50.0, "y0": 34.0, "x1": 72.0, "y1": 34.0})
KEEPERS = {"H": "H_1", "A": "A_1"}


def test_pc_versions_values():
    out = pc_versions(_scene(), ROW, KEEPERS, extent=105.0, direction=1)
    assert set(out) == {"pc_vel", "pc_novel", "pc_window"}
    assert all(0 <= v <= 1 for v in out.values())
    assert out["pc_vel"] > out["pc_novel"]          # alıcı hedefe doğru koşuyor
    assert out["pc_window"] == pytest.approx(out["pc_novel"])  # pencere tüm saha
    narrow = pc_versions(_scene(), ROW, KEEPERS, extent=40.0, direction=1)
    assert narrow["pc_window"] == 1.0               # [30, 70] penceresinde rakip yok


def test_pc_versions_nan_ball_skipped():
    assert pc_versions(_scene(ball=(np.nan, np.nan)), ROW, KEEPERS, extent=40.0, direction=1) is None


def test_compare_shapes():
    rng = np.random.default_rng(0)
    n = 600
    y = rng.integers(0, 2, n)
    df = pd.DataFrame({"match": np.repeat([1, 2, 3], n // 3), "possession": np.arange(n) // 4, "success": y,
                       "pc_vel": np.where(y == 1, 0.9, 0.1), "pc_novel": rng.uniform(0, 1, n),
                       "pc_window": rng.uniform(0, 1, n)})
    t = compare(df).set_index("model")
    assert list(t.index) == ["const", "pc_vel", "pc_novel", "pc_window", "novel-vel", "window-novel", "window-vel"]
    assert t.loc["pc_vel", "log_loss"] < t.loc["const", "log_loss"]
    assert t.loc["novel-vel", "diff"] > 0 and t.loc["novel-vel", "lo"] > 0


def test_pc_versions_window_without_keeper_uses_goal_line():
    # pencere [30, 70]; kaleci (100) pencere dışında. Alıcı H_9 (63) iki savunmacının (60, 65) arasında: ofsayt değil
    tr = pd.DataFrame({"period": [1], "time": [0.0], "ball_x": [50.0], "ball_y": [34.0],
                       "H_1_x": [5.0], "H_1_y": [34.0], "H_7_x": [50.0], "H_7_y": [34.0],
                       "H_9_x": [63.0], "H_9_y": [34.0], "A_1_x": [100.0], "A_1_y": [34.0],
                       "A_4_x": [60.0], "A_4_y": [40.0], "A_5_x": [65.0], "A_5_y": [20.0]},
                      index=pd.Index([10], name="frame"))
    for c in [c for c in tr.columns if c[:2] in ("H_", "A_")]:
        tr[c[:-2] + "_v" + c[-1]] = 0.0
    row = ROW.copy()
    row["x1"], row["y1"] = 63.0, 34.0
    out = pc_versions(tr, row, KEEPERS, extent=40.0, direction=1)
    assert out["pc_novel"] > 0.7
    assert out["pc_window"] > 0.7
