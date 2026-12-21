"""Olasılıksal alan kontrolü (Spearman 2018, "Beyond Expected Goals"), kendi uygulamamız.

Her oyuncu j için hedefe varış süresi τ_j = tepki + |(x_j + v_j·tepki) − hedef| / azami hız. Top hedefe
t_top = |top − hedef| / top hızı anında varır; o andan sonra j'nin topu kontrol etme hızı
dP_j/dT = (1 − ΣP) · f_j(T) · λ_j, f_j(T) = 1 / (1 + exp(−π/(√3σ) (T − τ_j))). Birimler: metre, saniye.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PCParams:
    reaction_time: float = 0.7
    max_speed: float = 5.0
    sigma: float = 0.45
    lam: float = 4.3
    gk_factor: float = 3.0
    ball_speed: float = 15.0
    dt: float = 0.04
    max_time: float = 10.0
    tol: float = 0.01


def _clean(xy, v, gk):
    xy = np.asarray(xy, float).reshape(-1, 2)
    v = np.zeros_like(xy) if v is None else np.nan_to_num(np.asarray(v, float).reshape(-1, 2))
    keep = np.isfinite(xy).all(1)
    is_gk = np.zeros(len(xy), bool)
    if gk is not None:
        is_gk[gk] = True
    return xy[keep], v[keep], is_gk[keep]


def pitch_control(att_xy, def_xy, ball_xy, targets, att_v=None, def_v=None, att_gk=None, def_gk=None,
                  params: PCParams = PCParams()) -> np.ndarray:
    """Her hedef için hücum eden takımın kontrol olasılığı A / (A + B); hücumcu yoksa 0, savunmacı yoksa 1."""
    targets = np.asarray(targets, float).reshape(-1, 2)
    a_xy, a_v, a_gk = _clean(att_xy, att_v, att_gk)
    d_xy, d_v, d_gk = _clean(def_xy, def_v, def_gk)
    m = len(targets)
    if len(a_xy) == 0:
        return np.zeros(m)
    if len(d_xy) == 0:
        return np.ones(m)

    pr = params
    xy = np.vstack([a_xy, d_xy])
    v = np.vstack([a_v, d_v])
    is_att = np.r_[np.ones(len(a_xy), bool), np.zeros(len(d_xy), bool)]
    lam = pr.lam * np.where(np.r_[a_gk, d_gk], pr.gk_factor, 1.0)[:, None]
    start = xy + v * pr.reaction_time
    tau = pr.reaction_time + np.hypot(start[:, None, 0] - targets[None, :, 0],
                                      start[:, None, 1] - targets[None, :, 1]) / pr.max_speed
    t_ball = np.hypot(targets[:, 0] - ball_xy[0], targets[:, 1] - ball_xy[1]) / pr.ball_speed
    k = np.pi / (np.sqrt(3.0) * pr.sigma)

    P = np.zeros((len(xy), m))
    remaining = np.ones(m)
    active = np.arange(m)
    for step in range(int(round(pr.max_time / pr.dt)) + 1):
        T = t_ball[active] + step * pr.dt
        f = 1.0 / (1.0 + np.exp(-k * (T[None, :] - tau[:, active])))
        P[:, active] += np.maximum(pr.dt * remaining[None, active] * f * lam, 0.0)
        remaining[active] = 1.0 - P[:, active].sum(0)
        active = active[remaining[active] >= pr.tol]  # her hedef kendi yakınsamasında durur
        if len(active) == 0:
            break
    A, B = P[is_att].sum(0), P[~is_att].sum(0)
    tot = A + B
    return np.where(tot > 0, A / np.where(tot > 0, tot, 1.0), 0.5)


def offside_mask(att_xy, def_xy, ball_xy, passer: int | None, attack_dir: int = 1,
                 length: float = 105.0, goal_line_defender: bool = False) -> np.ndarray:
    """True = ofsayt. Rakip yarı sahada ve max(top, sondan ikinci savunmacı) ötesindeki hücumcular (pası atan hariç).
    goal_line_defender: kaleci görünmüyorsa kale çizgisine sanal bir savunmacı eklenir (kaleci büyük olasılıkla
    görüntünün dışında, kalesinin önünde)."""
    att = np.asarray(att_xy, float).reshape(-1, 2)
    dfn = np.asarray(def_xy, float).reshape(-1, 2)
    dfn = dfn[np.isfinite(dfn).all(1)]
    if goal_line_defender:
        dfn = np.vstack([dfn, [[length if attack_dir == 1 else 0.0, 0.0]]])
    mask = np.zeros(len(att), bool)
    if len(dfn) < 2:
        return mask
    flip = (lambda x: x) if attack_dir == 1 else (lambda x: length - x)
    ax, dx, bx = flip(att[:, 0]), np.sort(flip(dfn[:, 0])), flip(float(ball_xy[0]))
    line = max(bx, dx[-2])
    mask = (ax > length / 2) & (ax > line)
    if passer is not None:
        mask[passer] = False
    return mask


def pitch_grid(nx: int = 50, ny: int = 32, length: float = 105.0, width: float = 68.0) -> np.ndarray:
    xs = (np.arange(nx) + 0.5) * length / nx
    ys = (np.arange(ny) + 0.5) * width / ny
    gx, gy = np.meshgrid(xs, ys)
    return np.column_stack([gx.ravel(), gy.ravel()])


def disk_points(center, radius: float = 9.144, step: float = 3.0) -> np.ndarray:
    n = int(np.floor(radius / step))
    off = np.arange(-n, n + 1) * step
    gx, gy = np.meshgrid(off, off)
    pts = np.column_stack([gx.ravel(), gy.ravel()])
    pts = pts[np.hypot(pts[:, 0], pts[:, 1]) <= radius + 1e-9]
    return pts + np.asarray(center, float)
