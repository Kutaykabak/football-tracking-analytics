"""Görüntü hattının ölçülen hatasından gürültü modeli; 360 çerçevelerini bu modelle bozmak.

Hata (metre; bileşenler boyuna ve derinlik) = kare ortak bileşeni + bireysel bileşen + derinlik dilimine göre sapma.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

BINS = (0.0, 20.0, 40.0)
YD_X, YD_Y = 120 / 105, 80 / 68  # metre → yarda
STRIP_YD = 5.0


@dataclass
class NoiseModel:
    depth_bias: np.ndarray
    cov_ind: np.ndarray
    cov_shared: np.ndarray
    p_miss: np.ndarray
    p_flip: float
    bins: tuple = field(default=BINS)

    def to_json(self) -> dict:
        return {"bins": list(self.bins), "depth_bias": np.asarray(self.depth_bias).tolist(),
                "cov_ind": np.asarray(self.cov_ind).tolist(), "cov_shared": np.asarray(self.cov_shared).tolist(),
                "p_miss": np.asarray(self.p_miss).tolist(), "p_flip": float(self.p_flip)}

    @classmethod
    def from_json(cls, d: dict) -> "NoiseModel":
        return cls(depth_bias=np.array(d["depth_bias"]), cov_ind=np.array(d["cov_ind"]),
                   cov_shared=np.array(d["cov_shared"]), p_miss=np.array(d["p_miss"]), p_flip=float(d["p_flip"]),
                   bins=tuple(d["bins"]))


def _psd(S: np.ndarray) -> np.ndarray:
    w, v = np.linalg.eigh((S + S.T) / 2)
    return v @ np.diag(np.clip(w, 0, None)) @ v.T


def fit_noise(errors: pd.DataFrame, frames: pd.DataFrame | None = None) -> NoiseModel:
    """Moment yöntemi: dilim başına derinlik sapması ve kare içi (bireysel) kovaryans; kare ortalamalarından ortak
    kovaryans; dilim başına kaçırma; tek takım değişimi oranı."""
    nb = len(BINS)
    if frames is not None and "calib_ok" in frames:
        # Kalibrasyonu kurulamayan karelerde hiç konum yok: oyuncu düzeyinde kaçırma sayılmaz, kapsam kaybıdır
        ok = frames.loc[frames.calib_ok.astype(bool), ["clip", "frame"]]
        errors = errors.merge(ok, on=["clip", "frame"], how="inner")
    m = errors[errors.matched].copy()
    bias = np.array([m.loc[m.depth_bin == b, "e_depth"].mean() if (m.depth_bin == b).any() else 0.0
                     for b in range(nb)])
    m["r_a"] = m.e_along
    m["r_d"] = m.e_depth - bias[m.depth_bin.to_numpy()]
    m["n"] = m.groupby(["clip", "frame"]).r_a.transform("size")
    m = m[m.n >= 3]
    g = m.groupby(["clip", "frame"])
    m["d_a"] = m.r_a - g.r_a.transform("mean")
    m["d_d"] = m.r_d - g.r_d.transform("mean")
    cov_ind = np.zeros((nb, 2, 2))
    for b in range(nb):
        s = m[m.depth_bin == b]
        if len(s):
            D = s[["d_a", "d_d"]].to_numpy()
            cov_ind[b] = (D.T @ D) / (1 - 1 / s.n.to_numpy()).sum()
    fm = g[["r_a", "r_d"]].mean()
    # Kare ortalamasının bireysel paydaşı: (1/n²) Σ_i Σ_ind[dilim_i]
    contrib = m.assign(k=m.depth_bin).groupby(["clip", "frame"]).apply(
        lambda s: cov_ind[s.k.to_numpy()].sum(axis=0) / len(s) ** 2, include_groups=False)
    cov_shared = np.zeros((2, 2))
    if len(fm) > 1:
        cov_shared = _psd(np.cov(fm.to_numpy().T) - np.mean(np.stack(contrib.to_numpy()), axis=0))
    p_miss = np.array([1 - errors.loc[errors.depth_bin == b, "matched"].mean() if (errors.depth_bin == b).any()
                       else 0.0 for b in range(nb)])
    team = errors.team_ok.dropna().astype(float)
    p_flip = float(1 - team.mean()) if len(team) else 0.0
    return NoiseModel(depth_bias=bias, cov_ind=cov_ind, cov_shared=cov_shared, p_miss=p_miss, p_flip=p_flip)


def near_side_360(visible_area, rng) -> tuple[int, bool]:
    """(−1: y = 0 kameraya yakın, +1: y = 80 yakın; yedek kural mı). Görünür alanın kameraya yakın kenarı dardır."""
    if visible_area is not None and len(visible_area) >= 6:
        p = np.asarray(visible_area, float).reshape(-1, 2)
        ymin, ymax = p[:, 1].min(), p[:, 1].max()
        lo, hi = p[p[:, 1] <= ymin + STRIP_YD, 0], p[p[:, 1] >= ymax - STRIP_YD, 0]
        if len(lo) >= 2 and len(hi) >= 2 and ymax - ymin > 2 * STRIP_YD:
            w_lo, w_hi = lo.max() - lo.min(), hi.max() - hi.min()
            if abs(w_lo - w_hi) >= STRIP_YD:
                return (-1 if w_lo < w_hi else 1), False
    return int(rng.choice([-1, 1])), True


def _bin(depth_m: float) -> int:
    return int(np.searchsorted(BINS, depth_m, side="right") - 1)


def corrupt_frame(frame: dict, model: NoiseModel, rng) -> dict:
    """Yeni çerçeve: pası atan değişmez; diğerleri dilimine göre silinir, kaydırılır, takım bayrağı çevrilebilir."""
    side, _ = near_side_360(frame.get("visible_area"), rng)
    y_near, away = (0.0, 1.0) if side == -1 else (80.0, -1.0)
    shared = rng.multivariate_normal([0.0, 0.0], model.cov_shared, method="eigh")
    out = []
    for p in frame.get("freeze_frame", []):
        if p.get("actor"):
            out.append(dict(p))
            continue
        x, y = p["location"][:2]
        b = _bin(abs(y - y_near) / YD_Y)
        if rng.random() < model.p_miss[b]:
            continue
        e = shared + rng.multivariate_normal([0.0, 0.0], model.cov_ind[b], method="eigh")
        e[1] += model.depth_bias[b]
        q = dict(p)
        q["location"] = [float(np.clip(x + e[0] * YD_X, 0, 120)), float(np.clip(y + away * e[1] * YD_Y, 0, 80))]
        if not p.get("keeper") and rng.random() < model.p_flip:
            q["teammate"] = not p.get("teammate")
        out.append(q)
    return {**frame, "freeze_frame": out}
