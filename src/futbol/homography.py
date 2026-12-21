"""Görüntü (piksel) → saha (metre) homografisi: normalize DLT, RANSAC ve iki kalibrasyon (kahin, anahtar nokta)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.futbol.gsr import IMG_H, IMG_W
from src.futbol.pitch_model import HALF_L, HALF_W, KEYPOINTS

SEED = 2026
KP_XY = np.array([k[2] for k in KEYPOINTS], float)


def _normaliser(p: np.ndarray) -> np.ndarray:
    c = p.mean(axis=0)
    d = np.sqrt(((p - c) ** 2).sum(axis=1)).mean()
    s = np.sqrt(2) / d if d > 0 else 1.0
    return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])


def apply_h(H: np.ndarray, uv) -> np.ndarray:
    p = np.c_[np.asarray(uv, float).reshape(-1, 2), np.ones(len(np.asarray(uv).reshape(-1, 2)))] @ H.T
    return p[:, :2] / p[:, 2:]


def dlt(src, dst) -> np.ndarray | None:
    """Normalize DLT (Hartley). < 4 nokta ya da bozuk (doğrusal) dizilimde None."""
    src, dst = np.asarray(src, float).reshape(-1, 2), np.asarray(dst, float).reshape(-1, 2)
    if len(src) < 4:
        return None
    Ts, Td = _normaliser(src), _normaliser(dst)
    s = np.c_[src, np.ones(len(src))] @ Ts.T
    d = np.c_[dst, np.ones(len(dst))] @ Td.T
    rows = []
    for (x, y, _), (u, v, _) in zip(s, d):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, sv, vt = np.linalg.svd(np.array(rows))
    if sv[-2] / sv[0] < 1e-8:
        return None
    H = np.linalg.inv(Td) @ vt[-1].reshape(3, 3) @ Ts
    if not np.isfinite(H).all() or abs(H[2, 2]) < 1e-12 or np.linalg.cond(H) > 1e7:
        return None
    return H / H[2, 2]


def ransac_h(src, dst, thresh: float = 1.0, iters: int = 500, seed: int = SEED):
    """(H, iç nokta maskesi). Eşik hedef uzayda (saha, metre). En az 4 iç nokta yoksa (None, maske)."""
    src, dst = np.asarray(src, float).reshape(-1, 2), np.asarray(dst, float).reshape(-1, 2)
    best = np.zeros(len(src), bool)
    if len(src) < 4:
        return None, best
    rng = np.random.default_rng(seed)
    for _ in range(iters):
        idx = rng.choice(len(src), 4, replace=False)
        H = dlt(src[idx], dst[idx])
        if H is None:
            continue
        with np.errstate(all="ignore"):
            err = np.hypot(*(apply_h(H, src) - dst).T)
        inl = err < thresh
        if inl.sum() > best.sum():
            best = inl
        if best.all():
            break
    if best.sum() < 4:
        return None, best
    return dlt(src[best], dst[best]), best


CENTRE_MARGIN_M = 30.0


def plausible(H) -> bool:
    """Sonlu ve iyi koşullu; görüntü merkezinde yön korunuyor (Jacobian > 0); görüntü merkezi sahanın en fazla 30 m
    dışına düşüyor; görüntünün alt köşeleri merkezle aynı tarafta (kameranın önünde). Saha köşeleri denetlenmez: ana
    kamerada yakın köşeler kameranın arka düzlemine düşebiliyor."""
    if H is None:
        return False
    H = np.asarray(H, float)
    if not np.isfinite(H).all():
        return False
    try:
        if np.linalg.cond(H) > 1e8:
            return False
    except np.linalg.LinAlgError:
        return False
    centre = np.array([IMG_W / 2, IMG_H / 2, 1.0])
    w = H[2] @ centre
    if abs(w) < 1e-12 or np.linalg.det(H) / w ** 3 <= 0:
        return False
    x, y = (H[:2] @ centre) / w
    if abs(x) > HALF_L + CENTRE_MARGIN_M or abs(y) > HALF_W + CENTRE_MARGIN_M:
        return False
    wb = np.array([[0, IMG_H, 1.0], [IMG_W, IMG_H, 1.0]]) @ H[2]
    return bool((np.sign(wb) == np.sign(w)).all())


def oracle_h(persons_frame: pd.DataFrame) -> np.ndarray | None:
    """Kahin kalibrasyon: o karedeki GT kişilerin ayak noktası ↔ `bbox_pitch` çiftlerinden DLT."""
    d = persons_frame.dropna(subset=["foot_u", "foot_v", "px", "py"])
    return dlt(d[["foot_u", "foot_v"]].to_numpy(), d[["px", "py"]].to_numpy())


def own_h(kp: np.ndarray, conf: np.ndarray, conf_min: float) -> np.ndarray | None:
    """Kendi kalibrasyon: güveni ≥ conf_min anahtar noktalardan RANSAC'lı DLT; en az 4 iç nokta ve makul H."""
    sel = np.asarray(conf) >= conf_min
    if sel.sum() < 4:
        return None
    H, inl = ransac_h(np.asarray(kp, float)[sel, :2], KP_XY[sel])
    if H is None or inl.sum() < 4 or not plausible(H):
        return None
    return H


class HTracker:
    """Klip içinde son geçerli H'yi en fazla `max_gap` kare (25 kare/sn → 2 sn) taşır."""

    def __init__(self, max_gap: int = 50):
        self.max_gap, self.last, self.last_frame = max_gap, None, None

    def update(self, frame: int, H):
        if H is not None:
            self.last, self.last_frame = H, frame
            return H
        if self.last is not None and frame - self.last_frame <= self.max_gap:
            return self.last
        return None
