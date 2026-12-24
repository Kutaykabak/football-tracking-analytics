"""Görüntü hattının ölçülen hatasından gürültü modeli; 360 çerçevelerini bu modelle bozmak.

Hata (metre; bileşenler boyuna ve derinlik) = kare ortak bileşeni + bireysel bileşen + derinlik dilimine göre sapma.
Ölçülen hata çok ağır kuyruklu ve kare kalitesine bağlı (bozuk homografili karede hem ortak kayma hem bireysel
yayılım büyük), bu yüzden bozmada normal dağılım değil, ölçülen bir karenin yeniden örneklenmesi kullanılır: o karenin
ortalaması ortak kayma, aynı karenin (mümkünse aynı dilimdeki) sapmaları bireysel hata. Kovaryanslar yalnız özet.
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
    shared_pool: np.ndarray | None = None  # (k, 2) kare ortalamaları (sapması çıkarılmış)
    dev_pool: np.ndarray | None = None  # (N, 2) kare içi sapmalar
    dev_frame: np.ndarray | None = None  # (N,) sapmanın karesi (shared_pool satırı)
    dev_bin: np.ndarray | None = None  # (N,) sapmanın derinlik dilimi
    _groups: dict | None = field(default=None, repr=False, compare=False)

    def to_json(self) -> dict:
        return {"bins": list(self.bins), "depth_bias": np.asarray(self.depth_bias).tolist(),
                "cov_ind": np.asarray(self.cov_ind).tolist(), "cov_shared": np.asarray(self.cov_shared).tolist(),
                "p_miss": np.asarray(self.p_miss).tolist(), "p_flip": float(self.p_flip),
                "shared_pool": None if self.shared_pool is None else np.round(self.shared_pool, 4).tolist(),
                "dev_pool": None if self.dev_pool is None else np.round(self.dev_pool, 4).tolist(),
                "dev_frame": None if self.dev_frame is None else np.asarray(self.dev_frame).tolist(),
                "dev_bin": None if self.dev_bin is None else np.asarray(self.dev_bin).tolist()}

    @classmethod
    def from_json(cls, d: dict) -> "NoiseModel":
        return cls(depth_bias=np.array(d["depth_bias"]), cov_ind=np.array(d["cov_ind"]),
                   cov_shared=np.array(d["cov_shared"]), p_miss=np.array(d["p_miss"]), p_flip=float(d["p_flip"]),
                   bins=tuple(d["bins"]),
                   shared_pool=None if d.get("shared_pool") is None else np.array(d["shared_pool"]).reshape(-1, 2),
                   dev_pool=None if d.get("dev_pool") is None else np.array(d["dev_pool"], float).reshape(-1, 2),
                   dev_frame=None if d.get("dev_frame") is None else np.array(d["dev_frame"], int),
                   dev_bin=None if d.get("dev_bin") is None else np.array(d["dev_bin"], int))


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
    dev_frame = g.ngroup().to_numpy()  # sıralı gruplar: fm satır sırasıyla aynı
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
    return NoiseModel(depth_bias=bias, cov_ind=cov_ind, cov_shared=cov_shared, p_miss=p_miss, p_flip=p_flip,
                      shared_pool=fm.to_numpy(), dev_pool=m[["d_a", "d_d"]].to_numpy(), dev_frame=dev_frame,
                      dev_bin=m.depth_bin.to_numpy().astype(int))


def _frame_groups(model: NoiseModel) -> dict:
    """Kare → sapma indeksleri ve (kare, dilim) → indeksler (bir kez hesaplanır)."""
    if model._groups is None:
        order = np.argsort(model.dev_frame, kind="stable")
        fr = model.dev_frame[order]
        cuts = np.flatnonzero(np.diff(fr)) + 1
        by_frame = {int(model.dev_frame[c[0]]): c for c in np.split(order, cuts) if len(c)}
        by_bin = {}
        for k, idx in by_frame.items():
            for b in np.unique(model.dev_bin[idx]):
                by_bin[(k, int(b))] = idx[model.dev_bin[idx] == b]
        model._groups = {"frame": by_frame, "bin": by_bin}
    return model._groups


def sample_errors(model: NoiseModel, bins, rng) -> np.ndarray:
    """Tek bir kare için (n, 2) hata (metre; boyuna, derinlik — derinlik sapması dahil). Havuz varsa ölçülen bir kare
    seçilir: ortalaması ortak kayma, aynı karenin aynı dilimdeki sapmaları (yoksa karenin bütün sapmaları) bireysel
    hata; havuz yoksa normal dağılım."""
    bins = np.asarray(bins, int)
    out = np.empty((len(bins), 2))
    if model.shared_pool is not None and len(model.shared_pool) and model.dev_pool is not None:
        grp = _frame_groups(model)
        k = int(rng.integers(len(model.shared_pool)))
        shared, own = model.shared_pool[k], grp["frame"][k]
        for i, b in enumerate(bins):
            cand = grp["bin"].get((k, int(b)), own)  # o karede bu dilimde oyuncu yoksa karenin tüm sapmaları
            out[i] = shared + model.dev_pool[cand[rng.integers(len(cand))]]
    else:
        shared = rng.multivariate_normal([0.0, 0.0], model.cov_shared, method="eigh")
        for i, b in enumerate(bins):
            out[i] = shared + rng.multivariate_normal([0.0, 0.0], model.cov_ind[b], method="eigh")
    out[:, 1] += np.asarray(model.depth_bias)[bins]
    return out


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
    players = frame.get("freeze_frame", [])
    bins = [_bin(abs(p["location"][1] - y_near) / YD_Y) for p in players]
    errs = sample_errors(model, bins, rng)
    out = []
    for p, b, e in zip(players, bins, errs):
        if p.get("actor"):
            out.append(dict(p))
            continue
        x, y = p["location"][:2]
        if rng.random() < model.p_miss[b]:
            continue
        q = dict(p)
        q["location"] = [float(np.clip(x + e[0] * YD_X, 0, 120)), float(np.clip(y + away * e[1] * YD_Y, 0, 80))]
        if not p.get("keeper") and rng.random() < model.p_flip:
            q["teammate"] = not p.get("teammate")
        out.append(q)
    return {**frame, "freeze_frame": out}
