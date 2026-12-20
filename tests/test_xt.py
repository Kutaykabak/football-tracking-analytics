import numpy as np
import pandas as pd
import pytest

from src.futbol.xt import GRID, cell_index, fit_xt, moves_and_shots, xt_value


def test_cell_index_clips_boundaries():
    ix, iy = cell_index(np.array([120.0, 0.0]), np.array([80.0, 0.0]))
    assert ix.tolist() == [15, 0] and iy.tolist() == [11, 0]


def test_xt_two_cell_chain():
    moves = pd.DataFrame({"x": [3], "y": [3], "end_x": [115], "end_y": [40], "success": [1]})
    shots = pd.DataFrame({"x": [115, 115], "y": [40, 40], "goal": [1, 0]})
    grid = fit_xt(moves, shots)
    assert grid.shape == GRID
    assert xt_value(grid, np.array([115.]), np.array([40.]))[0] == pytest.approx(0.5)
    assert xt_value(grid, np.array([3.]), np.array([3.]))[0] == pytest.approx(0.5)


def test_failed_moves_reduce_value():
    moves = pd.DataFrame({"x": [3, 3], "y": [3, 3], "end_x": [115, 115], "end_y": [40, 40],
                          "success": [1, 0]})
    shots = pd.DataFrame({"x": [115, 115], "y": [40, 40], "goal": [1, 0]})
    assert xt_value(fit_xt(moves, shots), np.array([3.]), np.array([3.]))[0] == pytest.approx(0.25)


def test_empty_cells_are_zero():
    moves = pd.DataFrame({"x": [3], "y": [3], "end_x": [115], "end_y": [40], "success": [1]})
    shots = pd.DataFrame({"x": [115], "y": [40], "goal": [1]})
    assert xt_value(fit_xt(moves, shots), np.array([60.]), np.array([40.]))[0] == 0


def test_moves_and_shots_from_events():
    events = [
        {"type": {"name": "Pass"}, "location": [10, 10],
         "pass": {"end_location": [20, 10], "outcome": {"name": "Incomplete"}}},
        {"type": {"name": "Pass"}, "location": [10, 10],
         "pass": {"end_location": [20, 10], "type": {"name": "Corner"}}},
        {"type": {"name": "Pass"}, "location": [10, 10],
         "pass": {"end_location": [20, 10], "outcome": {"name": "Pass Offside"}}},
        {"type": {"name": "Carry"}, "location": [20, 10], "carry": {"end_location": [30, 10]}},
        {"type": {"name": "Shot"}, "location": [110, 40],
         "shot": {"type": {"name": "Open Play"}, "outcome": {"name": "Goal"}}},
        {"type": {"name": "Shot"}, "location": [108, 40],
         "shot": {"type": {"name": "Penalty"}, "outcome": {"name": "Goal"}}},
    ]
    moves, shots = moves_and_shots(events)
    assert moves["success"].tolist() == [0, 1]
    assert shots["goal"].tolist() == [1]
