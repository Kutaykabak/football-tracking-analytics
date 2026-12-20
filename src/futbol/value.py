"""Pasın beklenen ve gerçekleşen değeri (xT ile), pasör tablosu."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.futbol.xt import PITCH, xt_value


def _opp_xt(end_x, end_y, grid) -> np.ndarray:
    return xt_value(grid, PITCH[0] - np.asarray(end_x, float), PITCH[1] - np.asarray(end_y, float))


def expected_value(p, x, y, end_x, end_y, grid) -> np.ndarray:
    """Pas öncesi durumun değeri xT(başlangıç); başarıda xT(bitiş), başarısızlıkta -xT_rakip(bitiş)."""
    p = np.asarray(p, float)
    start = xt_value(grid, x, y)
    return p * xt_value(grid, end_x, end_y) - (1 - p) * _opp_xt(end_x, end_y, grid) - start


def realized_value(success, x, y, end_x, end_y, grid) -> np.ndarray:
    ok = np.asarray(success) == 1
    start = xt_value(grid, x, y)
    return np.where(ok, xt_value(grid, end_x, end_y), -_opp_xt(end_x, end_y, grid)) - start


def passer_table(values: pd.DataFrame, effects: pd.DataFrame | None = None, min_passes: int = 200) -> pd.DataFrame:
    g = values.assign(added=values["realized"] - values["ev"]).groupby("player")
    t = pd.DataFrame({
        "team": g["team"].agg(lambda s: s.mode().iloc[0]),
        "n": g.size(),
        "ev_per_100": g["ev"].mean() * 100,
        "added_per_100": g["added"].mean() * 100,
    }).reset_index()
    t = t[t["n"] >= min_passes]
    if effects is not None:
        t = t.merge(effects, on="player", how="left").sort_values("mean", ascending=False)
    else:
        t = t.sort_values("added_per_100", ascending=False)
    return t.reset_index(drop=True)
