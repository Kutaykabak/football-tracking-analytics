"""Görüntü hattının hatası: kutu eşleştirme, saha konumu hatası (boyuna/derinlik), kaçırma, yanlış pozitif, takım."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from src.futbol.homography import apply_h
from src.futbol.pitch_model import HALF_L, HALF_W

DEPTH_BINS = (0.0, 20.0, 40.0)
OFF_PITCH_M = 5.0
EVAL_ROLES = ("player", "goalkeeper")
SEED = 2026


def iou_matrix(a, b) -> np.ndarray:
    """(x, y, w, h) kutuları arasında IoU."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    ax1, ay1, ax2, ay2 = a[:, 0, None], a[:, 1, None], (a[:, 0] + a[:, 2])[:, None], (a[:, 1] + a[:, 3])[:, None]
    bx1, by1, bx2, by2 = b[:, 0], b[:, 1], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax2, bx2) - np.maximum(ax1, bx1), 0, None)
    ih = np.clip(np.minimum(ay2, by2) - np.maximum(ay1, by1), 0, None)
    inter = iw * ih
    union = a[:, 2:3] * a[:, 3:4] + b[:, 2] * b[:, 3] - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1), 0.0)


def match_frame(pred, gt, iou_min: float = 0.5) -> list[tuple[int, int]]:
    """Macar algoritması (maliyet 1 − IoU); IoU ≥ iou_min olan (tahmin, GT) çiftleri."""
    if len(pred) == 0 or len(gt) == 0:
        return []
    iou = iou_matrix(pred, gt)
    r, c = linear_sum_assignment(1 - iou)
    return [(int(i), int(j)) for i, j in zip(r, c) if iou[i, j] >= iou_min]


def near_sign(foot_v, py) -> int:
    """Görüntüde aşağı (v büyük) gidildikçe saha y'si artıyorsa +1 (yakın kenar y = +34), azalıyorsa −1."""
    v, y = np.asarray(foot_v, float), np.asarray(py, float)
    ok = np.isfinite(v) & np.isfinite(y)
    if ok.sum() < 2 or np.std(v[ok]) == 0 or np.std(y[ok]) == 0:
        return 1
    return 1 if np.corrcoef(v[ok], y[ok])[0, 1] >= 0 else -1


def depth_of(py, sign: int):
    """Kameraya yakın kenar çizgisinden uzaklık (m)."""
    return np.abs(np.asarray(py, float) - HALF_W * sign)


def depth_bin(depth) -> int:
    return int(np.searchsorted(DEPTH_BINS, float(depth), side="right") - 1)


def project(pred: pd.DataFrame, H: dict) -> pd.DataFrame:
    """Ayak noktalarını saha konumuna (`pxp, pyp`) çevirir; H yoksa NaN."""
    out = pred.copy()
    out["pxp"], out["pyp"] = np.nan, np.nan
    for (clip, frame), g in pred.groupby(["clip", "frame"]):
        Hf = H.get((clip, frame))
        if Hf is None or len(g) == 0:
            continue
        xy = apply_h(Hf, g[["foot_u", "foot_v"]].to_numpy())
        out.loc[g.index, "pxp"], out.loc[g.index, "pyp"] = xy[:, 0], xy[:, 1]
    return out


def _on_pitch(x, y) -> np.ndarray:
    return (np.abs(x) <= HALF_L + OFF_PITCH_M) & (np.abs(y) <= HALF_W + OFF_PITCH_M)


def errors_table(gt: pd.DataFrame, pred: pd.DataFrame, H: dict, scenario: str,
                 team: pd.Series | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(GT başına satır: eşleşti mi, hata; kare başına sayımlar). `pred`'de `pxp, pyp` yoksa H ile izdüşürülür."""
    if "pxp" not in pred:
        pred = project(pred, H)
    pred = pred.copy()
    pred["team_pred"] = None if team is None else team.to_numpy()
    signs = {c: near_sign(g.foot_v, g.py) for c, g in gt[gt.role.isin(EVAL_ROLES)].groupby("clip")}
    rows, frames = [], []
    pred_groups = dict(tuple(pred.groupby(["clip", "frame"])))
    for (clip, frame), g in gt.groupby(["clip", "frame"]):
        players = g[g.role.isin(EVAL_ROLES)].reset_index(drop=True)
        refs = g[g.role == "referee"]
        p = pred_groups.get((clip, frame), pred.iloc[:0]).reset_index(drop=True)
        sign = signs.get(clip, 1)
        calib_ok = H.get((clip, frame)) is not None
        gt_depth = depth_of(players.py, sign)
        matched_gt: dict[int, int] = {}
        n_ref = 0
        if calib_ok and len(p):
            valid = _on_pitch(p.pxp.to_numpy(), p.pyp.to_numpy())
            for i, j in match_frame(p[["x", "y", "w", "h"]].to_numpy(), players[["x", "y", "w", "h"]].to_numpy()):
                if valid[i]:
                    matched_gt[j] = i
            free = [i for i in range(len(p)) if i not in matched_gt.values()]
            if free and len(refs):
                n_ref = len(match_frame(p.loc[free, ["x", "y", "w", "h"]].to_numpy(), refs[["x", "y", "w", "h"]].to_numpy()))
        for j, r in players.iterrows():
            if not np.isfinite(r.px) or not np.isfinite(r.py):
                continue
            row = {"clip": clip, "frame": frame, "scenario": scenario, "role": r.role, "gt_px": r.px, "gt_py": r.py,
                   "matched": j in matched_gt, "e_along": np.nan, "e_depth": np.nan, "depth": float(gt_depth[j]),
                   "depth_bin": depth_bin(gt_depth[j]), "team_ok": np.nan}
            if j in matched_gt:
                q = p.loc[matched_gt[j]]
                row["e_along"] = q.pxp - r.px
                row["e_depth"] = float(depth_of(q.pyp, sign)) - row["depth"]
                if r.role == "player" and q.team_pred is not None and r.team is not None:
                    row["team_ok"] = bool(q.team_pred == r.team)
            rows.append(row)
        n_match = len(matched_gt)
        frames.append({"clip": clip, "frame": frame, "scenario": scenario, "n_gt": len(players), "n_pred": len(p),
                       "n_match": n_match, "n_fp": len(p) - n_match if calib_ok else 0, "n_ref_conf": n_ref,
                       "calib_ok": calib_ok})
    return pd.DataFrame(rows), pd.DataFrame(frames)


def smooth_tracks(df: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    """İz başına (clip, track_id ≥ 0) ortalanmış kayan medyan; iz kimliği olmayanlar değişmez."""
    out = df.copy()
    tracked = out[out.track_id >= 0].sort_values(["clip", "track_id", "frame"])
    for col in ("pxp", "pyp"):
        sm = tracked.groupby(["clip", "track_id"])[col].transform(
            lambda s: s.rolling(window, center=True, min_periods=1).median())
        out.loc[sm.index, col] = sm
    return out


def _metrics(err: pd.DataFrame, frames: pd.DataFrame) -> dict:
    m = err[err.matched]
    e = np.hypot(m.e_along, m.e_depth)
    n_pred = frames.n_pred.sum()
    team = err.team_ok.dropna().astype(float)
    return {
        "median_error_m": float(np.median(e)) if len(e) else np.nan,
        "mean_error_m": float(e.mean()) if len(e) else np.nan,
        "p90_error_m": float(np.quantile(e, 0.9)) if len(e) else np.nan,
        "miss_rate": float(1 - err.matched.mean()) if len(err) else np.nan,
        "fp_rate": float(frames.n_fp.sum() / n_pred) if n_pred else np.nan,
        "ref_conf_rate": float(frames.n_ref_conf.sum() / n_pred) if n_pred else np.nan,
        "wrong_team": float(1 - team.mean()) if len(team) else np.nan,
        "calib_fail": float(1 - frames.calib_ok.mean()) if len(frames) else np.nan,
    }


def summary(err: pd.DataFrame, frames: pd.DataFrame, n_boot: int = 2000, seed: int = SEED) -> pd.DataFrame:
    """Senaryo × ölçü: değer ve klip kümeli bootstrap %95 aralığı."""
    rng = np.random.default_rng(seed)
    out = []
    for sc, e in err.groupby("scenario"):
        f = frames[frames.scenario == sc]
        point = _metrics(e, f)
        clips = np.array(sorted(e["clip"].unique()))
        by_e, by_f = dict(tuple(e.groupby("clip"))), dict(tuple(f.groupby("clip")))
        boots = []
        for _ in range(n_boot):
            pick = rng.choice(clips, len(clips), replace=True)
            boots.append(_metrics(pd.concat([by_e[c] for c in pick]),
                                  pd.concat([by_f[c] for c in pick if c in by_f])))
        bdf = pd.DataFrame(boots)
        for k, v in point.items():
            lo, hi = np.nanquantile(bdf[k], [0.025, 0.975]) if bdf[k].notna().any() else (np.nan, np.nan)
            out.append({"scenario": sc, "metric": k, "value": v, "lo": lo, "hi": hi})
    return pd.DataFrame(out)
