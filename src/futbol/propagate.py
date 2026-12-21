"""Görüntü hattı hatasının pas modeline yayılımı: bozulmuş 360 çerçevelerinden özellikleri yeniden hesaplamak."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.futbol.geometry import pass_geometry
from src.futbol.noise import NoiseModel, corrupt_frame

GEOM_COLS = ["nearest_opp_line", "opp_in_lane", "n_visible_opp", "n_visible_team", "visible_area", "pc_end"]


def noisy_features(passes: pd.DataFrame, frames_by_event: dict, model: NoiseModel, rng) -> pd.DataFrame:
    """`pass_geometry` sütunlarını bozulmuş çerçeveden yeniden hesaplar; diğer sütunlar ve sıra aynı kalır."""
    out = passes.copy()
    vals = []
    for r in passes.itertuples(index=False):
        frame = corrupt_frame(frames_by_event[r.event_id], model, rng)
        g = pass_geometry(frame, (r.x, r.y), (r.end_x, r.end_y))
        vals.append([g[c] for c in GEOM_COLS])
    out[GEOM_COLS] = np.array(vals, float).reshape(-1, len(GEOM_COLS))
    return out


def above_expected(df: pd.DataFrame, p, min_passes: int = 200) -> pd.Series:
    """Oyuncu başına ortalama başarı − ortalama tahmin (en az `min_passes` pas)."""
    d = pd.DataFrame({"player_id": df["player_id"].to_numpy(), "res": df["success"].to_numpy() - np.asarray(p)})
    g = d.groupby("player_id").res
    n = g.size()
    return g.mean()[n >= min_passes]


def ranking_change(clean: pd.Series, noisy: pd.Series, top: int = 20) -> dict:
    idx = clean.index.intersection(noisy.index)
    a, b = clean.loc[idx], noisy.loc[idx]
    k = min(top, len(idx))
    overlap = len(set(a.nlargest(k).index) & set(b.nlargest(k).index)) / k if k else np.nan
    return {"spearman": float(spearmanr(a, b)[0]), "top_overlap": float(overlap), "n_players": int(len(idx))}
