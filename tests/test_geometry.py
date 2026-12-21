import numpy as np
import pytest

from src.futbol.geometry import (DIST_CAP, in_lane, pass_geometry, point_segment_distance,
                                 polygon_area)


def test_point_segment_distance():
    pts = np.array([[5, 3], [-4, 0], [13, 4]], float)
    d = point_segment_distance(pts, np.array([0, 0.]), np.array([10, 0.]))
    np.testing.assert_allclose(d, [3, 4, 5])


def test_point_segment_distance_empty():
    d = point_segment_distance(np.empty((0, 2)), np.array([0, 0.]), np.array([10, 0.]))
    assert d.shape == (0,)


def test_point_segment_distance_zero_length_pass():
    d = point_segment_distance(np.array([[3, 4]], float), np.array([0, 0.]), np.array([0, 0.]))
    np.testing.assert_allclose(d, [5])


def test_in_lane_excludes_behind_and_beyond():
    pts = np.array([[5, 2], [5, 4], [-1, 0], [11, 0]], float)
    assert in_lane(pts, np.array([0, 0.]), np.array([10, 0.])).tolist() == [True, False, False, False]


def test_polygon_area_unit_square():
    assert polygon_area([0, 0, 1, 0, 1, 1, 0, 1]) == pytest.approx(1.0)


def test_pass_geometry_no_visible_opponents():
    frame = {"freeze_frame": [{"teammate": True, "actor": True, "keeper": False, "location": [50, 40]}],
             "visible_area": [0, 0, 120, 0, 120, 80, 0, 80]}
    g = pass_geometry(frame, (50, 40), (70, 40))
    assert g["nearest_opp_line"] == DIST_CAP and g["opp_in_lane"] == 0 and g["n_visible_team"] == 0
    assert g["n_visible_opp"] == 0 and g["visible_area"] == pytest.approx(9600)


def test_pass_geometry_counts_keeper_as_opponent():
    frame = {"freeze_frame": [
        {"teammate": True, "actor": True, "keeper": False, "location": [50, 40]},
        {"teammate": True, "actor": False, "keeper": False, "location": [60, 60]},
        {"teammate": False, "actor": False, "keeper": True, "location": [60, 41]},
        {"teammate": False, "actor": False, "keeper": False, "location": [100, 10]},
    ], "visible_area": [0, 0, 1, 0, 1, 1, 0, 1]}
    g = pass_geometry(frame, (50, 40), (70, 40))
    assert g["nearest_opp_line"] == pytest.approx(1.0)
    assert g["opp_in_lane"] == 1 and g["n_visible_opp"] == 2 and g["n_visible_team"] == 1


def _ff(*players):
    return {"freeze_frame": [{"teammate": t, "actor": a, "keeper": k, "location": list(loc)}
                             for t, a, k, loc in players], "visible_area": [0, 0, 120, 0, 120, 80, 0, 80]}


def test_pc_end_open_receiver():
    f = _ff((True, True, False, (50, 40)), (True, False, False, (70, 40)), (False, False, False, (100, 10)),
            (False, False, False, (95, 70)))
    assert pass_geometry(f, (50, 40), (70, 40))["pc_end"] > 0.9


def test_pc_end_opponent_on_target():
    f = _ff((True, True, False, (50, 40)), (True, False, False, (100, 70)), (False, False, False, (70, 40)),
            (False, False, False, (95, 10)))
    assert pass_geometry(f, (50, 40), (70, 40))["pc_end"] < 0.1


def test_pc_end_no_opponents_visible():
    f = _ff((True, True, False, (50, 40)), (True, False, False, (70, 40)))
    assert pass_geometry(f, (50, 40), (70, 40))["pc_end"] == 1.0


def test_pc_end_no_teammates_visible():
    f = _ff((True, True, False, (50, 40)), (False, False, False, (70, 40)))
    p = pass_geometry(f, (50, 40), (70, 40))["pc_end"]
    assert np.isfinite(p) and 0.0 <= p <= 1.0


def test_pc_end_offside_receiver_ignored():
    # alıcı (x = 100) iki savunmacının (80, 90) ve topun ötesinde: ofsayt, kontrol rakibe geçer
    f = _ff((True, True, False, (60, 40)), (True, False, False, (100, 40)), (False, False, False, (80, 30)),
            (False, False, False, (90, 50)))
    assert pass_geometry(f, (60, 40), (100, 40))["pc_end"] < 0.2


def test_pc_end_onside_when_keeper_not_visible():
    # alıcı (85) görünen iki savunmacının (80, 90) arasında, kaleci görünmüyor: ofsayt değil
    f = _ff((True, True, False, (60, 40)), (True, False, False, (85, 40)), (False, False, False, (80, 30)),
            (False, False, False, (90, 50)))
    assert pass_geometry(f, (60, 40), (85, 40))["pc_end"] > 0.8


def test_pc_end_offside_when_keeper_visible():
    # aynı sahne, ama 90'daki savunmacı kaleci: çizgi 80, alıcı ofsayt
    f = _ff((True, True, False, (60, 40)), (True, False, False, (85, 40)), (False, False, False, (80, 30)),
            (False, False, True, (90, 50)))
    assert pass_geometry(f, (60, 40), (85, 40))["pc_end"] < 0.5
