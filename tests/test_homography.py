import numpy as np
import pandas as pd
import pytest

from src.futbol.homography import HTracker, apply_h, dlt, oracle_h, own_h, plausible, ransac_h
from src.futbol.pitch_model import KEYPOINTS

# Görüntü → saha (metre) için gerçekçi bir homografi: ana kamera, orta saha
_IMG = np.array([[100, 300], [1800, 280], [2200, 1050], [-250, 1060]], float)
_PITCH = np.array([[-30, -34], [30, -34], [20, 10], [-20, 10]], float)


def _solve(src, dst):
    A, b = [], []
    for (x, y), (u, v) in zip(src, dst):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.append(u)
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y]); b.append(v)
    return np.append(np.linalg.solve(np.array(A), np.array(b)), 1).reshape(3, 3)


H_TRUE = _solve(_IMG, _PITCH)
RNG = np.random.default_rng(1)


def _pts(n):
    uv = np.c_[RNG.uniform(0, 1920, n), RNG.uniform(350, 1080, n)]
    return uv, apply_h(H_TRUE, uv)


def test_dlt_recovers_known_h():
    uv, xy = _pts(10)
    H = dlt(uv, xy)
    assert np.abs(apply_h(H, uv) - xy).max() < 1e-6
    assert H[2, 2] == pytest.approx(1.0)


def test_dlt_rejects_collinear():
    uv = np.c_[np.linspace(0, 1000, 5), np.linspace(0, 500, 5)]
    assert dlt(uv, apply_h(H_TRUE, uv)) is None
    assert dlt(uv[:3], apply_h(H_TRUE, uv[:3])) is None


def test_ransac_ignores_outliers():
    uv, xy = _pts(12)
    xy[:3] += 20.0
    H, inl = ransac_h(uv, xy)
    assert inl.sum() == 9 and not inl[:3].any()
    assert np.abs(apply_h(H, uv[3:]) - xy[3:]).max() < 1e-3


def test_plausible_rejects_flip():
    assert plausible(H_TRUE)
    flip = np.diag([1.0, -1.0, 1.0]) @ H_TRUE
    assert not plausible(flip)
    assert not plausible(np.zeros((3, 3)))


def test_tracker_holds_then_drops():
    t = HTracker()
    assert t.update(1, H_TRUE) is H_TRUE
    assert t.update(26, None) is H_TRUE
    assert t.update(80, None) is None


def test_own_h_needs_four():
    true = np.array([k[2] for k in KEYPOINTS])
    img = apply_h(np.linalg.inv(H_TRUE), true)
    kp = np.c_[img, np.ones(len(img))]
    conf = np.zeros(len(img))
    conf[[0, 1, 4]] = 0.9
    assert own_h(kp, conf, conf_min=0.5) is None
    conf[[0, 1, 4, 3, 2, 22, 23]] = 0.9
    H = own_h(kp, conf, conf_min=0.5)
    assert H is not None
    assert np.abs(apply_h(H, img[:5]) - true[:5]).max() < 1e-3


def test_oracle_h_from_persons():
    uv, xy = _pts(6)
    df = pd.DataFrame({"foot_u": uv[:, 0], "foot_v": uv[:, 1], "px": xy[:, 0], "py": xy[:, 1]})
    df.loc[5, ["px", "py"]] = np.nan
    H = oracle_h(df)
    assert np.abs(apply_h(H, uv[:5]) - xy[:5]).max() < 1e-6
    assert oracle_h(df.iloc[:3]) is None


def test_plausible_accepts_near_corner_behind_camera():
    # Gerçek bir GSR kahin H'si (valid SNGS-024, kare 1): saha köşelerinin bir kısmı kameranın arka düzleminde
    H = np.array([[-0.085055755093, 0.001725158464, 356.862003037742],
                  [0.082807520353, -0.711566231405, 373.36471717337],
                  [-0.000877666366, -0.015900394931, 1.0]])
    corners = np.array([[-52.5, -34, 1], [52.5, -34, 1], [52.5, 34, 1], [-52.5, 34, 1]]) @ np.linalg.inv(H)[2]
    assert not ((corners > 0).all() or (corners < 0).all())
    assert plausible(H)


def test_plausible_rejects_centre_far_off_pitch():
    far = np.array([[1, 0, 500.0], [0, 1, 0], [0, 0, 1]])
    assert not plausible(far)
