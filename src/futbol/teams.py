"""Forma rengiyle takım ayrımı: gövde bölgesinin (çim pikselleri atılmış) Lab ortalaması, klip başına k-means (k = 2)."""
from __future__ import annotations

import numpy as np
from matplotlib.colors import rgb_to_hsv
from scipy.cluster.vq import kmeans2

SEED = 2026
GRASS_HUE_DEG = (70.0, 170.0)  # OpenCV ölçeğinde 35–85
GRASS_SAT = 0.25
MIN_PIXELS = 20


def _rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB (0–255) → CIE Lab (D65)."""
    c = np.asarray(rgb, float) / 255.0
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    M = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]])
    xyz = c @ M.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], axis=-1)


def torso_colour(img: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray | None:
    """Kutunun (x, y, w, h) gövde bölgesindeki çim olmayan piksellerin Lab ortalaması; az piksel varsa None."""
    x, y, w, h = box
    H, W = img.shape[:2]
    r0, r1 = int(max(0, y + 0.15 * h)), int(min(H, y + 0.50 * h))
    c0, c1 = int(max(0, x + 0.25 * w)), int(min(W, x + 0.75 * w))
    if r1 <= r0 or c1 <= c0:
        return None
    px = img[r0:r1, c0:c1, :3].reshape(-1, 3).astype(float)
    hsv = rgb_to_hsv(px / 255.0)
    hue = hsv[:, 0] * 360
    grass = (hue >= GRASS_HUE_DEG[0]) & (hue <= GRASS_HUE_DEG[1]) & (hsv[:, 1] > GRASS_SAT)
    keep = px[~grass]
    if len(keep) < MIN_PIXELS:
        return None
    return _rgb_to_lab(keep).mean(axis=0)


def cluster_teams(feats, min_n: int = 10, seed: int = SEED) -> np.ndarray:
    """0/1 küme etiketi; özelliği None olan ya da geçerli özellik sayısı < min_n ise −1."""
    feats = list(feats)
    ok = np.array([f is not None for f in feats])
    out = np.full(len(feats), -1)
    if ok.sum() < min_n:
        return out
    X = np.array([f for f in feats if f is not None], float)
    rng = np.random.default_rng(seed)
    best, best_d = None, np.inf
    for _ in range(10):
        cent, lab = kmeans2(X, 2, minit="++", seed=rng)
        d = ((X - cent[lab]) ** 2).sum()
        if len(set(lab)) == 2 and d < best_d:
            best, best_d = lab, d
    if best is None:
        return out
    out[ok] = best
    return out


def map_to_gt(cluster: np.ndarray, gt_team: np.ndarray) -> tuple[np.ndarray, float]:
    """Klip içi çoğunluk eşlemesi (küme → GT takım adı) ve yanlış takım oranı (küme ve GT'si olanlarda)."""
    cluster = np.asarray(cluster)
    gt = np.asarray(gt_team, dtype=object)
    names = sorted({g for g in gt if g is not None and g == g})
    if len(names) == 1:
        names = names + ["?"]
    both = (cluster >= 0) & np.array([g is not None and g == g for g in gt])
    best_map, best_hits = (names[0], names[1]) if names else (None, None), -1
    for m in ((names[0], names[1]), (names[1], names[0])) if len(names) == 2 else []:
        hits = sum(m[c] == g for c, g in zip(cluster[both], gt[both]))
        if hits > best_hits:
            best_map, best_hits = m, hits
    team = np.array([best_map[c] if c >= 0 else None for c in cluster], dtype=object)
    n = int(both.sum())
    wrong = 0.0 if n == 0 else 1 - best_hits / n
    return team, float(wrong)
