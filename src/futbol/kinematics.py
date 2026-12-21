"""İzleme verisinden hız, kaleci ve hücum yönü."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from src.futbol.metrica import FPS, LENGTH


def player_ids(tr: pd.DataFrame, prefix: str) -> list[str]:
    return [c[:-2] for c in tr.columns if c.startswith(prefix + "_") and c.endswith("_x")]


def _smooth_runs(v: np.ndarray, window: int, polyorder: int) -> np.ndarray:
    """NaN'larla ayrılmış her kesintisiz parçayı ayrı süzer; pencereden kısa parçalar olduğu gibi kalır."""
    out = v.copy()
    ok = np.isfinite(v)
    edges = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0]))
    for a, b in zip(edges[::2], edges[1::2]):
        if b - a >= window:
            out[a:b] = savgol_filter(v[a:b], window, polyorder)
    return out


def add_velocities(tr: pd.DataFrame, window: int = 7, polyorder: int = 1, max_speed: float = 12.0) -> pd.DataFrame:
    """Her oyuncu için `_vx`, `_vy` (m/s); devre içinde fark, |v| > max_speed -> NaN, sonra Savitzky–Golay."""
    out = tr.copy()
    ids = player_ids(tr, "H") + player_ids(tr, "A")
    periods = tr["period"].to_numpy()
    new = {}
    for pid in ids:
        x, y = tr[pid + "_x"].to_numpy(float), tr[pid + "_y"].to_numpy(float)
        vx, vy = np.full(len(tr), np.nan), np.full(len(tr), np.nan)
        for p in np.unique(periods):
            m = np.flatnonzero(periods == p)
            dx, dy = np.diff(x[m]) * FPS, np.diff(y[m]) * FPS
            bad = np.hypot(dx, dy) > max_speed
            dx[bad], dy[bad] = np.nan, np.nan
            vx[m[1:]] = _smooth_runs(dx, window, polyorder)
            vy[m[1:]] = _smooth_runs(dy, window, polyorder)
        new[pid + "_vx"], new[pid + "_vy"] = vx, vy
    return pd.concat([out, pd.DataFrame(new, index=tr.index)], axis=1)


def goalkeepers(tr: pd.DataFrame) -> dict[str, str]:
    """1. devrenin ilk karesinde kale çizgilerinden birine en yakın oyuncu (takım başına)."""
    first = tr[tr["period"] == tr["period"].min()].iloc[0]
    out = {}
    for t in ("H", "A"):
        ids = [p for p in player_ids(tr, t) if np.isfinite(first[p + "_x"])]
        out[t] = min(ids, key=lambda p: min(first[p + "_x"], LENGTH - first[p + "_x"]))
    return out


def attack_direction(tr: pd.DataFrame, team: str, period: int) -> int:
    """+1: takım x'in arttığı yöne hücum ediyor. Kalecinin devre ortalaması (yoksa takım ortalaması) < 52,5 ise +1."""
    rows = tr[tr["period"] == period]
    gk = goalkeepers(tr)[team]
    x = rows[gk + "_x"].mean()
    if not np.isfinite(x):
        x = np.nanmean(rows[[p + "_x" for p in player_ids(tr, team)]].to_numpy())
    return 1 if x < LENGTH / 2 else -1
