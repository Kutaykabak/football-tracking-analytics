"""Top kaybı sonrası geri kazanma süresi: Kaplan–Meier, kişi-dönem tablosu, Bayesçi ayrık zamanlı tehlike."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.futbol.possessions import HORIZON


def kaplan_meier(T: np.ndarray, E: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """grid noktalarında S(t): t anına kadar geri kazanılmamış olma olasılığı."""
    T, E = np.asarray(T, float), np.asarray(E, int)
    times = np.unique(T[E == 1])
    at_risk = np.array([(T >= t).sum() for t in times])
    deaths = np.array([((T == t) & (E == 1)).sum() for t in times])
    surv = np.cumprod(1.0 - deaths / at_risk) if len(times) else np.array([])
    idx = np.searchsorted(times, np.asarray(grid, float), side="right")
    return np.where(idx == 0, 1.0, surv[np.maximum(idx - 1, 0)] if len(times) else 1.0)


def regain_within(df: pd.DataFrame, k: float = 5.0) -> float:
    return float(((df["event"] == 1) & (df["T"] <= k)).mean())


def person_period(df: pd.DataFrame, horizon: float = HORIZON) -> pd.DataFrame:
    """Her kayıp için 1 sn'lik dilimler; y = 1 yalnız olaylı kaybın son diliminde."""
    T = np.clip(df["T"].to_numpy(float), 0.1, horizon)
    n = np.ceil(T).astype(int)
    loss_id = np.repeat(np.arange(len(df)), n)
    out = df.reset_index(drop=True).iloc[loss_id].reset_index(drop=True)
    out["loss_id"] = loss_id
    out["bin"] = np.concatenate([np.arange(k) for k in n]) if len(n) else np.array([], int)
    last = out["bin"].to_numpy() == (n[loss_id] - 1)
    out["y"] = (last & (df["event"].to_numpy()[loss_id] == 1)).astype(int)
    return out
