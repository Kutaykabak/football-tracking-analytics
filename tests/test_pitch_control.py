import timeit

import numpy as np
import pytest

from src.futbol.pitch_control import PCParams, disk_points, offside_mask, pitch_control, pitch_grid

T = np.array([[50.0, 30.0]])
BALL = np.array([40.0, 30.0])


def test_symmetric_is_half():
    p = pitch_control(np.array([[50.0, 40.0]]), np.array([[50.0, 20.0]]), BALL, T)
    assert p[0] == pytest.approx(0.5, abs=0.01)


def test_attacker_on_target_dominates():
    p = pitch_control(np.array([[50.0, 30.0]]), np.array([[80.0, 30.0]]), BALL, T)
    assert p[0] > 0.99


def test_empty_sides():
    empty = np.empty((0, 2))
    assert pitch_control(empty, np.array([[50.0, 30.0]]), BALL, T)[0] == 0.0
    assert pitch_control(np.array([[50.0, 30.0]]), empty, BALL, T)[0] == 1.0


def test_velocity_toward_target_helps():
    att, dfn = np.array([[50.0, 40.0]]), np.array([[50.0, 20.0]])
    still = pitch_control(att, dfn, BALL, T)[0]
    moving = pitch_control(att, dfn, BALL, T, att_v=np.array([[0.0, -5.0]]))[0]
    assert moving > still + 0.1


def test_keeper_factor():
    att, dfn = np.array([[50.0, 40.0]]), np.array([[50.0, 20.0]])
    assert pitch_control(att, dfn, BALL, T, def_gk=0)[0] < pitch_control(att, dfn, BALL, T)[0] - 0.1


def test_target_off_pitch():
    p = pitch_control(np.array([[10.0, 60.0]]), np.array([[20.0, 50.0]]), BALL, np.array([[-3.0, 70.0]]))
    assert 0.0 <= p[0] <= 1.0


def test_nan_players_ignored():
    att, dfn = np.array([[50.0, 40.0]]), np.array([[50.0, 20.0]])
    base = pitch_control(att, dfn, BALL, T)[0]
    p = pitch_control(np.vstack([att, [np.nan, np.nan]]), np.vstack([dfn, [np.nan, 5.0]]), BALL, T,
                      att_v=np.array([[0.0, 0.0], [np.nan, np.nan]]))[0]
    assert np.isfinite(p) and p == pytest.approx(base)


def test_many_targets_match_single():
    att, dfn = np.array([[50.0, 40.0], [70.0, 10.0]]), np.array([[50.0, 20.0], [30.0, 50.0]])
    targets = np.array([[50.0, 30.0], [60.0, 20.0], [20.0, 60.0]])
    many = pitch_control(att, dfn, BALL, targets)
    one = [pitch_control(att, dfn, BALL, targets[i:i + 1])[0] for i in range(3)]
    assert many == pytest.approx(one, abs=1e-9)


def test_offside_mask():
    dfn = np.array([[80.0, 30.0], [100.0, 34.0]])
    att = np.array([[60.0, 30.0], [90.0, 20.0], [70.0, 40.0]])
    m = offside_mask(att, dfn, np.array([60.0, 30.0]), passer=0)
    assert list(m) == [False, True, False]
    assert not offside_mask(np.array([[90.0, 20.0]]), dfn, np.array([95.0, 30.0]), passer=0)[0]
    assert not offside_mask(att, dfn[:1], np.array([60.0, 30.0]), passer=None).any()


def test_offside_mask_left_attack():
    dfn = 105.0 - np.array([[80.0, 30.0], [100.0, 34.0]])
    att = 105.0 - np.array([[60.0, 30.0], [90.0, 20.0]])
    m = offside_mask(att, dfn, att[0], passer=0, attack_dir=-1)
    assert list(m) == [False, True]


def test_offside_own_half_never():
    dfn = np.array([[30.0, 30.0], [40.0, 34.0]])
    att = np.array([[20.0, 30.0], [45.0, 20.0]])
    assert not offside_mask(att, dfn, np.array([20.0, 30.0]), passer=0).any()


def test_grid_and_disk():
    g = pitch_grid()
    assert g.shape == (1600, 2) and g[:, 0].min() > 0 and g[:, 0].max() < 105 and g[:, 1].max() < 68
    d = disk_points(np.array([50.0, 30.0]))
    r = np.hypot(d[:, 0] - 50, d[:, 1] - 30)
    assert (r <= 9.144 + 1e-9).all() and (r == 0).any() and len(d) > 20


def test_params_defaults():
    p = PCParams()
    assert (p.reaction_time, p.max_speed, p.sigma, p.lam, p.gk_factor, p.ball_speed) == (0.7, 5.0, 0.45, 4.3, 3.0, 15.0)


def test_speed_single_target():
    rng = np.random.default_rng(0)
    att, dfn = rng.uniform(0, 68, (11, 2)), rng.uniform(0, 68, (11, 2))
    t = min(timeit.repeat(lambda: pitch_control(att, dfn, BALL, T), number=20, repeat=3)) / 20
    assert t < 0.005


def test_offside_virtual_keeper_on_goal_line():
    # kaleci görünmüyor: çizgi görünen ikinci en geri savunmacı değil, en geri görünen savunmacı olmalı
    dfn = np.array([[80.0, 30.0], [90.0, 34.0]])
    att = np.array([[60.0, 30.0], [85.0, 20.0]])
    assert list(offside_mask(att, dfn, att[0], passer=0)) == [False, True]
    assert list(offside_mask(att, dfn, att[0], passer=0, goal_line_defender=True)) == [False, False]
    left = offside_mask(105.0 - att, 105.0 - dfn, 105.0 - att[0], passer=0, attack_dir=-1, goal_line_defender=True)
    assert list(left) == [False, False]
    # tek görünen savunmacı + sanal kaleci: çizgi o savunmacı
    assert list(offside_mask(att, dfn[:1], att[0], passer=0, goal_line_defender=True)) == [False, True]
