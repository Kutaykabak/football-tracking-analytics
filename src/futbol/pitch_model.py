"""GSR saha modeli: çizgiler (metre, köken saha ortası) ve çizgi etiketlerinden 24 anahtar nokta.

Koordinatlar: x ∈ [−52,5; 52,5] (sağ kale +x), y ∈ [−34; 34] (`Side line top` y = −34).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.futbol.gsr import IMG_H, IMG_W

HALF_L, HALF_W = 52.5, 34.0
BIG_X, BIG_Y = 52.5 - 16.5, 20.16
SMALL_X, SMALL_Y = 52.5 - 5.5, 9.16
CIRCLE_R = 9.15

LINE_SEGMENTS: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {
    "Side line top": ((-HALF_L, -HALF_W), (HALF_L, -HALF_W)),
    "Side line bottom": ((-HALF_L, HALF_W), (HALF_L, HALF_W)),
    "Side line left": ((-HALF_L, -HALF_W), (-HALF_L, HALF_W)),
    "Side line right": ((HALF_L, -HALF_W), (HALF_L, HALF_W)),
    "Middle line": ((0.0, -HALF_W), (0.0, HALF_W)),
}
for _s, _sx in (("left", -1), ("right", 1)):
    for _kind, _x, _y in (("Big rect.", BIG_X, BIG_Y), ("Small rect.", SMALL_X, SMALL_Y)):
        LINE_SEGMENTS[f"{_kind} {_s} main"] = ((_sx * _x, -_y), (_sx * _x, _y))
        LINE_SEGMENTS[f"{_kind} {_s} top"] = ((_sx * HALF_L, -_y), (_sx * _x, -_y))
        LINE_SEGMENTS[f"{_kind} {_s} bottom"] = ((_sx * HALF_L, _y), (_sx * _x, _y))


def _kp(l1: str, l2: str, xy: tuple[float, float], suffix: str = ""):
    return (f"{l1} x {l2}{suffix}", (l1, l2), (float(xy[0]), float(xy[1])))


KEYPOINTS: list[tuple[str, tuple[str, str], tuple[float, float]]] = []
for _side, _y in (("top", -HALF_W), ("bottom", HALF_W)):
    KEYPOINTS += [_kp(f"Side line {_side}", "Side line left", (-HALF_L, _y)),
                  _kp(f"Side line {_side}", "Middle line", (0.0, _y)),
                  _kp(f"Side line {_side}", "Side line right", (HALF_L, _y))]
for _s, _sx in (("left", -1), ("right", 1)):
    for _kind, _x, _y in (("Big rect.", BIG_X, BIG_Y), ("Small rect.", SMALL_X, SMALL_Y)):
        KEYPOINTS += [_kp(f"{_kind} {_s} main", f"{_kind} {_s} top", (_sx * _x, -_y)),
                      _kp(f"{_kind} {_s} main", f"{_kind} {_s} bottom", (_sx * _x, _y)),
                      _kp(f"{_kind} {_s} top", f"Side line {_s}", (_sx * HALF_L, -_y)),
                      _kp(f"{_kind} {_s} bottom", f"Side line {_s}", (_sx * HALF_L, _y))]
KEYPOINTS += [_kp("Middle line", "Circle central", (0.0, -CIRCLE_R), " (top)"),
              _kp("Middle line", "Circle central", (0.0, CIRCLE_R), " (bottom)")]
_INDEX = {k[0]: i for i, k in enumerate(KEYPOINTS)}


def pitch_xy(name: str) -> tuple[float, float]:
    return KEYPOINTS[_INDEX[name]][2]


def fit_line(pts: np.ndarray) -> np.ndarray:
    """Toplam en küçük kareler doğrusu (a, b, c): a·u + b·v + c = 0, a² + b² = 1."""
    pts = np.asarray(pts, float)
    c0 = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - c0)
    n = vt[-1]
    return np.array([n[0], n[1], -n @ c0])


def _inside(u: float, v: float, margin: float) -> bool:
    return -margin <= u <= IMG_W + margin and -margin <= v <= IMG_H + margin


def _circle_crossings(line: np.ndarray, pts: np.ndarray) -> list[np.ndarray]:
    """Doğrunun, açıya göre sıralanıp kapatılan yuvarlak çokgeninin kenarlarını kestiği noktalar."""
    c = pts.mean(axis=0)
    order = np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))
    poly = pts[order]
    s = poly @ line[:2] + line[2]
    out = []
    for i in range(len(poly)):
        j = (i + 1) % len(poly)
        if s[i] == 0:
            out.append(poly[i])
        elif s[i] * s[j] < 0:
            t = s[i] / (s[i] - s[j])
            out.append(poly[i] + t * (poly[j] - poly[i]))
    return out


def keypoints_from_lines(lines: pd.DataFrame, margin: float = 10) -> np.ndarray:
    """Bir karenin çizgi noktaları (`line, u, v`) → (24, 3): u, v, görünürlük. Görünmeyen: 0, 0, 0."""
    out = np.zeros((len(KEYPOINTS), 3))
    pts = {name: g[["u", "v"]].to_numpy(float) for name, g in lines.groupby("line")}
    fitted = {name: fit_line(p) for name, p in pts.items() if name != "Circle central" and len(p) >= 2}
    for i, (_, (l1, l2), _) in enumerate(KEYPOINTS):
        if l2 == "Circle central":
            continue
        if l1 not in fitted or l2 not in fitted:
            continue
        h = np.cross(fitted[l1], fitted[l2])
        if abs(h[2]) < 1e-12:
            continue
        u, v = h[0] / h[2], h[1] / h[2]
        if _inside(u, v, margin):
            out[i] = (u, v, 1)
    if "Middle line" in fitted and len(pts.get("Circle central", [])) >= 3:
        cross = _circle_crossings(fitted["Middle line"], pts["Circle central"])
        if len(cross) == 2:
            top, bottom = sorted(cross, key=lambda p: p[1])
            for name, p in (("Middle line x Circle central (top)", top),
                            ("Middle line x Circle central (bottom)", bottom)):
                if _inside(p[0], p[1], margin):
                    out[_INDEX[name]] = (p[0], p[1], 1)
    return out
