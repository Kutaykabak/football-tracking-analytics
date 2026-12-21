import numpy as np
import pandas as pd
import pytest

from src.futbol.pitch_model import KEYPOINTS, LINE_SEGMENTS, fit_line, keypoints_from_lines, pitch_xy

W, H_IMG = 1920, 1080


def _h_from_4(src, dst):
    """Test yardımcısı: 4 eşlemeden tam homografi (saha → görüntü)."""
    A, b = [], []
    for (x, y), (u, v) in zip(src, dst):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.append(u)
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y]); b.append(v)
    h = np.linalg.solve(np.array(A, float), np.array(b, float))
    return np.append(h, 1.0).reshape(3, 3)


H = _h_from_4([(-10, -34), (52.5, -34), (52.5, 34), (-10, 34)],
              [(100, 200), (1800, 230), (2300, 1050), (-200, 1000)])


def _proj(pts):
    p = np.c_[np.asarray(pts, float), np.ones(len(pts))] @ H.T
    return p[:, :2] / p[:, 2:]


def _inside(uv):
    return (uv[:, 0] >= 0) & (uv[:, 0] <= W) & (uv[:, 1] >= 0) & (uv[:, 1] <= H_IMG)


def _scene(drop=()):
    rows = []
    for name, (a, b) in LINE_SEGMENTS.items():
        if name in drop:
            continue
        t = np.linspace(0, 1, 40)
        uv = _proj(np.outer(1 - t, a) + np.outer(t, b))
        uv = uv[_inside(uv)]
        if len(uv) >= 2:
            idx = np.linspace(0, len(uv) - 1, 4).round().astype(int)
            rows += [{"line": name, "u": u, "v": v} for u, v in uv[idx]]
    ang = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    uv = _proj(np.c_[9.15 * np.cos(ang), 9.15 * np.sin(ang)])
    rows += [{"line": "Circle central", "u": u, "v": v} for u, v in uv[_inside(uv)]]
    return pd.DataFrame(rows)


def test_keypoint_table():
    assert len(KEYPOINTS) == 24
    names = [k[0] for k in KEYPOINTS]
    assert len(set(names)) == 24
    assert pitch_xy("Big rect. left main x Big rect. left top") == pytest.approx((-36.0, -20.16))
    circle = sorted(k[2] for k in KEYPOINTS if "Circle central" in k[1])
    assert circle == [pytest.approx((0.0, -9.15)), pytest.approx((0.0, 9.15))]


def test_fit_line_unit_normal():
    l = fit_line(np.array([[0.0, 1.0], [1.0, 2.0], [2.0, 3.0]]))
    assert l[0] ** 2 + l[1] ** 2 == pytest.approx(1.0)
    assert abs(l @ [5.0, 6.0, 1.0]) < 1e-9


def test_keypoints_recovered():
    kp = keypoints_from_lines(_scene())
    assert kp.shape == (24, 3)
    true = _proj([k[2] for k in KEYPOINTS])
    checked = 0
    for i, (name, (l1, l2), _) in enumerate(KEYPOINTS):
        if kp[i, 2] == 1:
            assert np.hypot(*(kp[i, :2] - true[i])) < 0.5, name
            checked += 1
    assert checked >= 8
    assert kp[[k[0] for k in KEYPOINTS].index("Middle line x Circle central (top)"), 2] == 1


def test_keypoint_outside_image_not_labelled():
    kp = keypoints_from_lines(_scene())
    i = [k[0] for k in KEYPOINTS].index("Side line bottom x Side line right")
    assert kp[i, 2] == 0 and kp[i, 0] == 0 and kp[i, 1] == 0


def test_missing_line_not_labelled():
    kp = keypoints_from_lines(_scene(drop=("Big rect. right main",)))
    for i, (_, lines, _) in enumerate(KEYPOINTS):
        if "Big rect. right main" in lines:
            assert kp[i, 2] == 0
    full = keypoints_from_lines(_scene())
    assert any(full[i, 2] == 1 for i, (_, l, _) in enumerate(KEYPOINTS) if "Big rect. right main" in l)
