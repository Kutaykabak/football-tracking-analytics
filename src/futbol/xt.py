"""Beklenen tehdit (xT) ızgarası, Karun Singh'in yinelemeli yöntemi."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.futbol.passes import classify_outcome, is_open_play

GRID = (16, 12)
PITCH = (120.0, 80.0)


def cell_index(x, y) -> tuple[np.ndarray, np.ndarray]:
    x, y = np.asarray(x, float), np.asarray(y, float)
    ix = np.clip((x / PITCH[0] * GRID[0]).astype(int), 0, GRID[0] - 1)
    iy = np.clip((y / PITCH[1] * GRID[1]).astype(int), 0, GRID[1] - 1)
    return ix, iy


def _flat(x, y) -> np.ndarray:
    ix, iy = cell_index(x, y)
    return ix * GRID[1] + iy


def fit_xt(moves: pd.DataFrame, shots: pd.DataFrame, max_iter: int = 100, tol: float = 1e-6) -> np.ndarray:
    n = GRID[0] * GRID[1]
    shot_c = np.bincount(_flat(shots.x, shots.y), minlength=n).astype(float)
    goal_c = np.bincount(_flat(shots.x, shots.y), weights=shots.goal.astype(float), minlength=n)
    src = _flat(moves.x, moves.y)
    move_c = np.bincount(src, minlength=n).astype(float)

    total = shot_c + move_c
    with np.errstate(invalid="ignore", divide="ignore"):
        s = np.where(total > 0, shot_c / total, 0.0)
        m = np.where(total > 0, move_c / total, 0.0)
        g = np.where(shot_c > 0, goal_c / shot_c, 0.0)

    ok = moves.success.to_numpy() == 1
    T = np.zeros((n, n))
    np.add.at(T, (src[ok], _flat(moves.end_x[ok], moves.end_y[ok])), 1.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        T = np.where(move_c[:, None] > 0, T / move_c[:, None], 0.0)

    xt = np.zeros(n)
    for _ in range(max_iter):
        new = s * g + m * (T @ xt)
        done = np.max(np.abs(new - xt)) < tol
        xt = new
        if done:
            break
    return xt.reshape(GRID)


def xt_value(grid: np.ndarray, x, y) -> np.ndarray:
    ix, iy = cell_index(x, y)
    return grid[ix, iy]


def moves_and_shots(events: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    moves, shots = [], []
    for e in events:
        t = e["type"]["name"]
        if t == "Pass" and is_open_play(e["pass"]):
            ok = classify_outcome(e["pass"])
            if ok is None:
                continue
            ex, ey = e["pass"]["end_location"][:2]
            moves.append((*e["location"][:2], ex, ey, ok))
        elif t == "Carry":
            ex, ey = e["carry"]["end_location"][:2]
            moves.append((*e["location"][:2], ex, ey, 1))
        elif t == "Shot" and e["shot"]["type"]["name"] != "Penalty":
            shots.append((*e["location"][:2], int(e["shot"]["outcome"]["name"] == "Goal")))
    return (pd.DataFrame(moves, columns=["x", "y", "end_x", "end_y", "success"]),
            pd.DataFrame(shots, columns=["x", "y", "goal"]))
