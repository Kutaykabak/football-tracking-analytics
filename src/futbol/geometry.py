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


SB_TO_M = np.array([105.0 / 120.0, 68.0 / 80.0])


def frame_control(frame: dict, ball, targets, attackers_are_teammates: bool = True, offside: bool = True) -> np.ndarray:
    """360 çerçevesinde hızsız alan kontrolü (metre). Hücum eden takım: teammate == attackers_are_teammates.
    Ofsayt yalnız hücumcular için, hücum yönü +x (StatsBomb olayları hep olayı yapan takımın yönünde)."""
    from src.futbol.pitch_control import offside_mask, pitch_control

    ff = frame.get("freeze_frame", [])
    att = [p for p in ff if bool(p.get("teammate")) == attackers_are_teammates]
    dfn = [p for p in ff if bool(p.get("teammate")) != attackers_are_teammates]
    a_xy = np.array([p["location"] for p in att], float).reshape(-1, 2) * SB_TO_M
    d_xy = np.array([p["location"] for p in dfn], float).reshape(-1, 2) * SB_TO_M
    ball_m = np.asarray(ball, float) * SB_TO_M
    keep = np.ones(len(att), bool)
    if offside:
        actor = next((i for i, p in enumerate(att) if p.get("actor")), None)
        no_keeper = not any(p.get("keeper") for p in dfn)
        keep = ~offside_mask(a_xy, d_xy, ball_m, actor, attack_dir=1, goal_line_defender=no_keeper)
    att_k = [p for p, k in zip(att, keep) if k]
    a_gk = next((i for i, p in enumerate(att_k) if p.get("keeper")), None)
    d_gk = next((i for i, p in enumerate(dfn) if p.get("keeper")), None)
    return pitch_control(a_xy[keep], d_xy, ball_m, np.asarray(targets, float).reshape(-1, 2) * SB_TO_M,
                         att_gk=a_gk, def_gk=d_gk)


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
        "pc_end": float(frame_control(frame, a, b[None, :])[0]),
    }
