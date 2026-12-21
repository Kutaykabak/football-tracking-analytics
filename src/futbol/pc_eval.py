"""Metrica'da alan kontrolünün pas başarısını açıklaması: hızlı, hızsız ve 360 penceresiyle hızsız."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.futbol.evaluate import metrics, paired_bootstrap
from src.futbol.kinematics import player_ids
from src.futbol.metrica import LENGTH
from src.futbol.pitch_control import offside_mask, pitch_control

_FLOW = {"PASS", "BALL LOST", "RECOVERY", "SET PIECE", "SHOT"}
_NOT_PASS = ("CLEARANCE", "THEFT", "OFFSIDE")
COLUMNS = ["period", "frame", "team", "passer", "x0", "y0", "x1", "y1", "success", "possession"]
VERSIONS = ("pc_vel", "pc_novel", "pc_window")


def pass_attempts(events: pd.DataFrame) -> pd.DataFrame:
    """PASS = başarılı; uygun BALL LOST = başarısız pas; duran toptan gelen paslar dışarıda."""
    ev = events.reset_index(drop=True)
    flow = ev[ev["type"].isin(_FLOW)]
    possession = pd.Series((flow["team"] != flow["team"].shift()).cumsum() - 1, index=flow.index)
    set_pieces = set(zip(ev.loc[ev["type"] == "SET PIECE", "team"], ev.loc[ev["type"] == "SET PIECE", "start_frame"]))

    ok = ev["type"] == "PASS"
    lost = ((ev["type"] == "BALL LOST") & ev["x1"].notna() & ev["y1"].notna()
            & (ev["end_frame"] > ev["start_frame"])
            & ~ev["subtype"].str.contains("|".join(_NOT_PASS), regex=True))
    keep = (ok | lost) & ~pd.Series([(t, f) in set_pieces for t, f in zip(ev["team"], ev["start_frame"])])
    out = ev[keep]
    return pd.DataFrame({
        "period": out["period"].to_numpy(), "frame": out["start_frame"].to_numpy(), "team": out["team"].to_numpy(),
        "passer": out["from"].to_numpy(), "x0": out["x0"].to_numpy(), "y0": out["y0"].to_numpy(),
        "x1": out["x1"].to_numpy(), "y1": out["y1"].to_numpy(), "success": ok[keep].astype(int).to_numpy(),
        "possession": possession.reindex(out.index).to_numpy(),
    }, columns=COLUMNS)


def visible_x_extent(frames: list[dict]) -> np.ndarray:
    """Her 360 görünür alan çokgeninin x açıklığı, metre."""
    out = []
    for f in frames:
        xs = np.asarray(f.get("visible_area") or [], float)[0::2]
        if len(xs):
            out.append((xs.max() - xs.min()) * LENGTH / 120.0)
    return np.asarray(out)


def window_mask(xy, ball_x: float, extent: float, length: float = LENGTH) -> np.ndarray:
    lo = float(np.clip(ball_x - extent / 2, 0.0, max(length - extent, 0.0)))
    x = np.asarray(xy, float).reshape(-1, 2)[:, 0]
    return np.isfinite(x) & (x >= lo) & (x <= lo + extent)


def _side(tr_row: pd.Series, ids: list[str]):
    xy = np.array([[tr_row[p + "_x"], tr_row[p + "_y"]] for p in ids], float).reshape(-1, 2)
    v = np.array([[tr_row.get(p + "_vx", 0.0), tr_row.get(p + "_vy", 0.0)] for p in ids], float).reshape(-1, 2)
    return xy, v


def pc_versions(tr: pd.DataFrame, row, keepers: dict[str, str], extent: float, direction: int) -> dict | None:
    """Pasın bitiş noktasında pası atan takımın kontrolü, üç sürüm. Top konumu yoksa None."""
    s = tr.loc[row["frame"]]
    ball = np.array([s["ball_x"], s["ball_y"]], float)
    if not np.isfinite(ball).all():
        return None
    team, opp = row["team"], ("A" if row["team"] == "H" else "H")
    a_ids = [p for p in player_ids(tr, team) if np.isfinite(s[p + "_x"])]
    d_ids = [p for p in player_ids(tr, opp) if np.isfinite(s[p + "_x"])]
    a_xy, a_v = _side(s, a_ids)
    d_xy, d_v = _side(s, d_ids)
    passer = a_ids.index(f"{team}_{row['passer']}") if f"{team}_{row['passer']}" in a_ids else None
    a_gk = a_ids.index(keepers[team]) if keepers[team] in a_ids else None
    d_gk = d_ids.index(keepers[opp]) if keepers[opp] in d_ids else None
    target = np.array([[row["x1"], row["y1"]]], float)

    def run(a_keep, d_keep, vel: bool) -> float:
        ax, av, dx, dv = a_xy[a_keep], a_v[a_keep], d_xy[d_keep], d_v[d_keep]
        p_idx = None if passer is None or not a_keep[passer] else int(a_keep[:passer].sum())
        gk_a = None if a_gk is None or not a_keep[a_gk] else int(a_keep[:a_gk].sum())
        gk_d = None if d_gk is None or not d_keep[d_gk] else int(d_keep[:d_gk].sum())
        on = ~offside_mask(ax, dx, ball, p_idx, attack_dir=direction, goal_line_defender=gk_d is None)
        if gk_a is not None:
            gk_a = int(on[:gk_a].sum()) if on[gk_a] else None
        return float(pitch_control(ax[on], dx, ball, target, att_v=av[on] if vel else None,
                                   def_v=dv if vel else None, att_gk=gk_a, def_gk=gk_d)[0])

    all_a, all_d = np.ones(len(a_ids), bool), np.ones(len(d_ids), bool)
    return {"pc_vel": run(all_a, all_d, True), "pc_novel": run(all_a, all_d, False),
            "pc_window": run(window_mask(a_xy, ball[0], extent), window_mask(d_xy, ball[0], extent), False)}


def _logit(p):
    p = np.clip(np.asarray(p, float), 0.001, 0.999)
    return np.log(p / (1 - p))


def _oof(df: pd.DataFrame, col: str | None) -> np.ndarray:
    """Her maç bir kat: diğer maçlarla kurulan modelin tahmini."""
    out = np.empty(len(df))
    y = df["success"].to_numpy()
    for m in df["match"].unique():
        te = (df["match"] == m).to_numpy()
        if col is None:
            out[te] = y[~te].mean()
        else:
            X = _logit(df[col].to_numpy())[:, None]
            out[te] = LogisticRegression().fit(X[~te], y[~te]).predict_proba(X[te])[:, 1]
    return out


def compare(df: pd.DataFrame, cols=VERSIONS) -> pd.DataFrame:
    y = df["success"].to_numpy()
    groups = df["match"].astype(str) + "_" + df["possession"].astype(str)
    preds = {"const": _oof(df, None)} | {c: _oof(df, c) for c in cols}
    rows = [{"model": k} | metrics(y, p) for k, p in preds.items()]
    for a, b in (("pc_novel", "pc_vel"), ("pc_window", "pc_novel"), ("pc_window", "pc_vel")):
        rows.append({"model": f"{a[3:]}-{b[3:]}"} | paired_bootstrap(y, preds[a], preds[b], groups))
    return pd.DataFrame(rows, columns=["model", "log_loss", "brier", "auc", "diff", "lo", "hi"])
