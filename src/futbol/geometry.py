"""Pas anı geometrisi: rakiplerin pas çizgisine göre konumu ve görünür alan."""
from __future__ import annotations

import numpy as np

LANE_WIDTH = 3.0  # yard
DIST_CAP = 20.0  # yard


def _projection(points: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Noktaların a→b doğrusu üzerindeki izdüşüm parametresi t ve izdüşüm noktası."""
    ab = b - a
    denom = float(ab @ ab)
    if denom == 0.0:
        t = np.zeros(len(points))
    else:
        t = (points - a) @ ab / denom
    return t, a + np.outer(t, ab)


def point_segment_distance(points: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    points = np.asarray(points, float).reshape(-1, 2)
    if len(points) == 0:
        return np.empty(0)
    t, _ = _projection(points, a, b)
    closest = a + np.outer(np.clip(t, 0.0, 1.0), b - a)
    return np.linalg.norm(points - closest, axis=1)


def in_lane(points: np.ndarray, a: np.ndarray, b: np.ndarray, width: float = LANE_WIDTH) -> np.ndarray:
    points = np.asarray(points, float).reshape(-1, 2)
    if len(points) == 0:
        return np.zeros(0, bool)
    t, proj = _projection(points, a, b)
    dist = np.linalg.norm(points - proj, axis=1)
    return (t > 0) & (t < 1) & (dist <= width)


def polygon_area(flat: list[float]) -> float:
    xy = np.asarray(flat, float).reshape(-1, 2)
    x, y = xy[:, 0], xy[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2.0)


def pass_geometry(frame: dict, start, end) -> dict:
    a, b = np.asarray(start, float), np.asarray(end, float)
    ff = frame.get("freeze_frame", [])
    opp = np.array([p["location"] for p in ff if not p.get("teammate")], float).reshape(-1, 2)
    n_team = sum(1 for p in ff if p.get("teammate") and not p.get("actor"))
    d = point_segment_distance(opp, a, b)
    return {
        "nearest_opp_line": float(min(d.min(), DIST_CAP)) if len(d) else DIST_CAP,
        "opp_in_lane": int(in_lane(opp, a, b).sum()),
        "n_visible_opp": int(len(opp)),
        "n_visible_team": int(n_team),
        "visible_area": polygon_area(frame.get("visible_area", [])) if frame.get("visible_area") else 0.0,
    }
