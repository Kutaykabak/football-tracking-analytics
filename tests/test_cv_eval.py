import numpy as np
import pandas as pd
import pytest

from src.futbol.cv_eval import (depth_bin, depth_of, errors_table, iou_matrix, match_frame, near_sign, project,
                                smooth_tracks, summary)

I = np.eye(3)  # görüntü = saha (test için)


def _boxes(rows):
    return np.array(rows, float)


def test_iou_matrix():
    a = _boxes([[0, 0, 10, 10]])
    b = _boxes([[0, 0, 10, 10], [5, 0, 10, 10], [50, 50, 5, 5]])
    assert iou_matrix(a, b)[0] == pytest.approx([1.0, 50 / 150, 0.0])


def test_match_frame_iou_gate():
    gt = _boxes([[0, 0, 10, 10], [100, 0, 10, 10]])
    pred = _boxes([[0, 0, 10, 10], [1, 0, 10, 10], [105, 0, 10, 10]])
    m = match_frame(pred, gt)
    assert len(m) == 1 and m[0][1] == 0
    assert match_frame(_boxes([[5, 0, 10, 10]]), gt[:1]) == []


def test_near_sign():
    py = np.array([-30.0, -10.0, 5.0, 25.0])
    assert near_sign(py * 10 + 600, py) == 1
    assert near_sign(-py * 10 + 600, py) == -1


def test_errors_depth_bins():
    assert depth_of(30.0, 1) == pytest.approx(4.0)
    assert depth_of(30.0, -1) == pytest.approx(64.0)
    assert depth_bin(4.0) == 0 and depth_bin(20.0) == 1 and depth_bin(64.0) == 2


def _gt(frame, rows):
    return pd.DataFrame([{"clip": "c", "frame": frame, "role": r, "team": t, "x": x, "y": y, "w": 10.0, "h": 10.0,
                          "foot_u": x + 5, "foot_v": y + 10, "px": x + 5, "py": y + 10} for r, t, x, y in rows])


def _pred(frame, rows):
    return pd.DataFrame([{"clip": "c", "frame": frame, "x": x, "y": y, "w": 10.0, "h": 10.0, "cls": 0,
                          "conf": 0.9, "track_id": -1, "foot_u": x + 5, "foot_v": y + 10} for x, y in rows])


def test_errors_table_basic():
    gt = pd.concat([_gt(1, [("player", "left", 0, 0), ("player", "right", 20, 10), ("referee", None, 40, 0)]),
                    _gt(2, [("player", "left", 0, 20)])], ignore_index=True)
    pred = pd.concat([_pred(1, [(1, 0), (40, 0)]), _pred(2, [(0, 20)])], ignore_index=True)
    err, frames = errors_table(gt, pred, {("c", 1): I, ("c", 2): I}, "B")
    assert len(err) == 3 and err.matched.sum() == 2
    m = err[(err.frame == 1) & err.matched].iloc[0]
    assert m.e_along == pytest.approx(1.0) and m.e_depth == pytest.approx(0.0)
    f1 = frames[frames.frame == 1].iloc[0]
    assert (f1.n_gt, f1.n_pred, f1.n_match, f1.n_ref_conf, f1.n_fp) == (2, 2, 1, 1, 1)
    assert set(err.scenario) == {"B"}


def test_failed_calibration_counts_as_missed():
    gt = _gt(3, [("player", "left", 0, 0)] * 5)
    pred = _pred(3, [(0, 0)])
    err, frames = errors_table(gt, pred, {("c", 3): None}, "B")
    assert len(err) == 5 and not err.matched.any() and err.e_along.isna().all()
    assert not frames.iloc[0].calib_ok and frames.iloc[0].n_match == 0


def test_off_pitch_prediction_is_invalid():
    gt = _gt(4, [("player", "left", 0, 0)])
    pred = _pred(4, [(0, 0)])
    far = np.array([[1, 0, 200.0], [0, 1, 0], [0, 0, 1]])  # 200 m sağa kaydırır
    err, frames = errors_table(gt, pred, {("c", 4): far}, "B")
    assert not err.matched.any() and frames.iloc[0].n_fp == 1


def test_team_ok():
    gt = _gt(5, [("player", "left", 0, 0), ("player", "right", 30, 0)])
    pred = _pred(5, [(0, 0), (30, 0)])
    err, _ = errors_table(gt, pred, {("c", 5): I}, "B", team=pd.Series(["left", "left"]))
    assert list(err.sort_values("gt_px").team_ok) == [True, False]


def test_smooth_tracks_removes_spike():
    df = pd.DataFrame({"clip": "c", "track_id": 7, "frame": [1, 6, 11, 16, 21],
                       "pxp": [0.0, 1.0, 12.0, 3.0, 4.0], "pyp": 0.0})
    s = smooth_tracks(df)
    assert s.sort_values("frame").pxp.iloc[2] == pytest.approx(3.0)
    untracked = df.assign(track_id=-1)
    assert smooth_tracks(untracked).pxp.tolist() == df.pxp.tolist()


def test_project_none_h():
    p = project(_pred(1, [(0, 0)]), {("c", 1): None})
    assert p.pxp.isna().all()


def test_summary_bootstrap_by_clip():
    rows = [{"clip": c, "frame": f, "scenario": "B", "role": "player", "matched": True, "e_along": e,
             "e_depth": 0.0, "depth": 10.0, "depth_bin": 0, "team_ok": True, "gt_px": 0.0, "gt_py": 0.0}
            for c, e in (("a", 1.0), ("b", 3.0)) for f in range(5)]
    frames = pd.DataFrame([{"clip": c, "frame": f, "scenario": "B", "n_gt": 1, "n_pred": 1, "n_match": 1, "n_fp": 0,
                            "n_ref_conf": 0, "calib_ok": True} for c in "ab" for f in range(5)])
    s = summary(pd.DataFrame(rows), frames, n_boot=200).set_index(["scenario", "metric"])
    r = s.loc[("B", "mean_error_m")]
    assert r.value == pytest.approx(2.0) and 1.0 <= r.lo <= r.value <= r.hi <= 3.0
    assert s.loc[("B", "miss_rate")].value == 0.0


def test_select_conf_det_prefers_f1():
    from src.futbol.cv_eval import select_conf_det
    gt = _gt(1, [("player", "left", 0, 0), ("player", "left", 30, 0)])
    dets = pd.concat([_pred(1, [(0, 0), (30, 0), (60, 0)])], ignore_index=True)
    dets["conf"] = [0.9, 0.6, 0.2]
    thr, table = select_conf_det(gt, dets, grid=(0.1, 0.5, 0.7))
    assert thr == 0.5
    assert table.set_index("thr").loc[0.7, "f1"] < table.set_index("thr").loc[0.5, "f1"]


def test_build_h_own_uses_tracker():
    from src.futbol.cv_eval import build_h
    from src.futbol.homography import KP_XY, apply_h
    Hinv = np.array([[10.0, 0, 960], [0, 10.0, 540], [0, 0, 1]])  # saha → görüntü
    img = apply_h(Hinv, KP_XY)
    rows = [{"clip": "c", "frame": 1, "k": k, "u": u, "v": v, "conf": 0.9} for k, (u, v) in enumerate(img)]
    rows += [{"clip": "c", "frame": 6, "k": k, "u": 0.0, "v": 0.0, "conf": 0.0} for k in range(24)]
    rows += [{"clip": "c", "frame": 101, "k": k, "u": 0.0, "v": 0.0, "conf": 0.0} for k in range(24)]
    H = build_h("own", pd.DataFrame(rows), conf_min=0.5)
    assert H[("c", 1)] is not None and H[("c", 6)] is H[("c", 1)] and H[("c", 101)] is None
    assert np.abs(apply_h(H[("c", 1)], img[:3]) - KP_XY[:3]).max() < 1e-6


def test_depth_error_signed_beyond_near_line():
    gt = _gt(5, [("player", "left", 0, 23)])  # py = 33: yakın kenardan (y = 34) 1 m içeride
    pred = _pred(5, [(0, 23)])
    shift = np.array([[1, 0, 0], [0, 1, 4.0], [0, 0, 1]])  # tahmin y = 37: yakın kenarın 3 m dışında
    err, _ = errors_table(gt, pred, {("c", 5): shift}, "B")
    r = err.iloc[0]
    assert r.matched and r.depth == pytest.approx(1.0)
    assert r.e_depth == pytest.approx(-4.0)  # kameraya doğru 4 m (mutlak değer +2 verirdi)


def test_fp_rate_counts_only_calibrated_frames():
    from src.futbol.cv_eval import _metrics

    err = pd.DataFrame([{"matched": True, "e_along": 0.0, "e_depth": 0.0, "team_ok": True}])
    frames = pd.DataFrame([{"n_pred": 2, "n_fp": 1, "n_ref_conf": 0, "calib_ok": True},
                           {"n_pred": 8, "n_fp": 0, "n_ref_conf": 0, "calib_ok": False}])
    assert _metrics(err, frames)["fp_rate"] == pytest.approx(0.5)

