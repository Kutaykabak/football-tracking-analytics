"""Metrica: top kaybından sonra kaybeden takımın topun çevresindeki alan kontrolü nasıl değişiyor (gösterim)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.futbol.kinematics import player_ids
from src.futbol.metrica import FPS
from src.futbol.pitch_control import disk_points, pitch_control

WINDOW = 5 * FPS  # 5 sn = 125 kare


def metrica_losses(events: pd.DataFrame) -> pd.DataFrame:
    """BALL LOST'tan sonra ilk rakip RECOVERY = kayıp anı; kaybeden 125 kare içinde RECOVERY yaparsa (arada duran top
    yoksa) regained5 = 1. Rakip topu almadan duran top ya da kaybedenin kendi RECOVERY'si gelirse kayıp sayılmaz."""
    ev = events.reset_index(drop=True)
    rows = []
    for i in np.flatnonzero((ev["type"] == "BALL LOST").to_numpy()):
        loser, period = ev.at[i, "team"], ev.at[i, "period"]
        t0 = None
        for j in range(i + 1, len(ev)):
            e = ev.iloc[j]
            if e["period"] != period or e["type"] == "SET PIECE" or (e["type"] == "RECOVERY" and e["team"] == loser):
                break
            if e["type"] == "RECOVERY":
                t0, k = int(e["start_frame"]), j
                break
        if t0 is None:
            continue
        regained, t_regain = 0, np.nan
        for j in range(k + 1, len(ev)):
            e = ev.iloc[j]
            if e["period"] != period or e["type"] == "SET PIECE" or e["start_frame"] - t0 > WINDOW:
                break
            if e["type"] == "RECOVERY" and e["team"] == loser:
                regained, t_regain = 1, (e["start_frame"] - t0) / FPS
                break
        rows.append({"period": period, "t0_frame": t0, "loser": loser, "regained5": regained, "t_regain": t_regain})
    return pd.DataFrame(rows, columns=["period", "t0_frame", "loser", "regained5", "t_regain"])


def scene(tr: pd.DataFrame, frame: int, team: str, keepers: dict[str, str]) -> dict:
    """Bir karede `team` (hücum sayılan taraf) ve rakibinin konum, hız, kaleci indeksi ve top konumu."""
    s = tr.loc[frame]
    other = "A" if team == "H" else "H"

    def side(t):
        ids = [p for p in player_ids(tr, t) if np.isfinite(s[p + "_x"])]
        xy = np.array([[s[p + "_x"], s[p + "_y"]] for p in ids], float).reshape(-1, 2)
        v = np.array([[s.get(p + "_vx", 0.0), s.get(p + "_vy", 0.0)] for p in ids], float).reshape(-1, 2)
        return xy, v, (ids.index(keepers[t]) if keepers[t] in ids else None)

    a_xy, a_v, a_gk = side(team)
    d_xy, d_v, d_gk = side(other)
    return {"att_xy": a_xy, "att_v": a_v, "att_gk": a_gk, "def_xy": d_xy, "def_v": d_v, "def_gk": d_gk,
            "ball": np.array([s["ball_x"], s["ball_y"]], float)}


def scene_control(sc: dict, targets, velocities: bool = True) -> np.ndarray:
    return pitch_control(sc["att_xy"], sc["def_xy"], sc["ball"], targets,
                         att_v=sc["att_v"] if velocities else None, def_v=sc["def_v"] if velocities else None,
                         att_gk=sc["att_gk"], def_gk=sc["def_gk"])


def _disk_control(tr: pd.DataFrame, frame: int, loser: str, keepers: dict[str, str]) -> float | None:
    sc = scene(tr, frame, loser, keepers)
    if not np.isfinite(sc["ball"]).all():
        return None
    return float(scene_control(sc, disk_points(sc["ball"])).mean())


def control_change(tr: pd.DataFrame, loss_row, keepers: dict[str, str], seconds: float = 2.0) -> float | None:
    """Kaybedenin topun 10 yarda çevresindeki ortalama kontrolü (hızlı): t0 + seconds eksi t0."""
    t0 = int(loss_row["t0_frame"])
    t1 = t0 + int(round(seconds * FPS))
    if t0 not in tr.index or t1 not in tr.index:
        return None
    if tr.at[t0, "period"] != loss_row["period"] or tr.at[t1, "period"] != loss_row["period"]:
        return None
    c0 = _disk_control(tr, t0, loss_row["loser"], keepers)
    c1 = _disk_control(tr, t1, loss_row["loser"], keepers)
    return None if c0 is None or c1 is None else c1 - c0
