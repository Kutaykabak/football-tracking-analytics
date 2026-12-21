import numpy as np
import pandas as pd
import pytest

from src.futbol.cv_models import DET_CLASSES, FLIP_IDX, boxes_to_rows, det_label_lines, kp_label_line
from src.futbol.pitch_model import KEYPOINTS


def _persons(rows):
    return pd.DataFrame(rows, columns=["role", "x", "y", "w", "h"])


def test_det_labels_normalised():
    lines = det_label_lines(_persons([("player", 960, 540, 192, 108), ("referee", 10, 10, 20, 40),
                                      ("goalkeeper", 1900, 1000, 60, 120)]))
    assert len(lines) == 3
    cls, cx, cy, w, h = map(float, lines[0].split())
    assert cls == 0 and (cx, cy, w, h) == pytest.approx((0.55, 0.55, 0.1, 0.1))
    assert lines[1].split()[0] == "2"
    _, cx, cy, w, h = map(float, lines[2].split())
    assert cx + w / 2 == pytest.approx(1.0) and cy + h / 2 == pytest.approx(1.0)
    assert w == pytest.approx(20 / 1920) and h == pytest.approx(80 / 1080)


def test_det_classes():
    assert DET_CLASSES == ["player", "goalkeeper", "referee"]


def test_kp_label_line():
    kp = np.zeros((24, 3))
    kp[0] = (960, 540, 1)
    f = kp_label_line(kp).split()
    assert len(f) == 5 + 24 * 3
    assert f[:5] == ["0", "0.5", "0.5", "1", "1"]
    assert list(map(float, f[5:8])) == pytest.approx([0.5, 0.5, 2])
    assert f[8:11] == ["0", "0", "0"]


def test_flip_idx_is_involution():
    names = [k[0] for k in KEYPOINTS]
    assert len(FLIP_IDX) == 24
    for i, j in enumerate(FLIP_IDX):
        assert FLIP_IDX[j] == i
        assert names[j] == names[i].replace("left", "§").replace("right", "left").replace("§", "right")
    assert FLIP_IDX[names.index("Side line top x Middle line")] == names.index("Side line top x Middle line")


def test_boxes_to_rows_foot_point():
    df = boxes_to_rows("SNGS-1", 6, np.array([[100, 200, 140, 300]]), np.array([0]), np.array([0.9]))
    r = df.iloc[0]
    assert (r.foot_u, r.foot_v, r.w, r.h, r.x, r.y) == (120, 300, 40, 100, 100, 200)
    assert r["clip"] == "SNGS-1" and r["frame"] == 6 and r["track_id"] == -1
