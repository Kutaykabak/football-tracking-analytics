"""Açık oyundaki top kayıpları ve topun geri kazanılma süresi (sağkalım verisi).

Top kontrolü olaylardan izlenir (pas, top sürme, top alma, top kazanma, başarılı araya girme, kaleci tutuşu).
StatsBomb'un `possession` alanı kullanılmaz: rakibin kısa süreli kontrolünü yeni bir sahiplik saymadığı için
hızlı geri kazanmaları (karşı presin kendisi) gizler.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.futbol.passes import SET_PIECES

HORIZON = 20.0  # sn
NEAR = 10.0  # yarda
COUNTERPRESS_WINDOW = 5.0  # sn
_CONTROL = {"Pass", "Carry", "Ball Receipt*", "Dribble", "Shot", "Ball Recovery", "Interception", "Goal Keeper"}
_INTERCEPT_OK = {"Won", "Success In Play"}
_KEEPER_OK = {("Collected", "Success"), ("Keeper Sweeper", "Claim")}

COLUMNS = ["match_id", "team", "opponent", "period", "minute", "t0", "x", "y", "score_diff", "T", "event",
           "censor", "restart_by", "own_near", "opp_near", "pc_near", "has_frame", "counterpress"]


def event_seconds(e: dict) -> float:
    h, m, s = e["timestamp"].split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def control_team(e: dict) -> str | None:
    """Bu olay, takımının topu kontrol ettiğini gösteriyorsa takımın adı; yoksa None."""
    t = e["type"]["name"]
    if t not in _CONTROL:
        return None
    if t == "Ball Receipt*" and "outcome" in e.get("ball_receipt", {}):
        return None
    if t == "Ball Recovery" and e.get("ball_recovery", {}).get("recovery_failure"):
        return None
    if t == "Interception" and e.get("interception", {}).get("outcome", {}).get("name") not in _INTERCEPT_OK:
        return None
    if t == "Goal Keeper":
        gk = e.get("goalkeeper", {})
        if (gk.get("type", {}).get("name"), gk.get("outcome", {}).get("name")) not in _KEEPER_OK:
            return None
    return e["team"]["name"]


def _is_restart(e: dict) -> bool:
    return e["type"]["name"] == "Pass" and e["pass"].get("type", {}).get("name") in SET_PIECES


def score_timeline(events: list[dict]) -> list[tuple[int, float, str]]:
    teams = {e["team"]["name"] for e in events}
    goals = []
    for e in events:
        t = e["type"]["name"]
        if t == "Shot" and e.get("shot", {}).get("outcome", {}).get("name") == "Goal":
            goals.append((e["period"], event_seconds(e), e["team"]["name"]))
        elif t == "Own Goal Against":
            other = [x for x in teams if x != e["team"]["name"]]
            if other:
                goals.append((e["period"], event_seconds(e), other[0]))
    return goals


def _score_diff(goals, team: str, period: int, t: float) -> int:
    before = [g for g in goals if (g[0], g[1]) < (period, t)]
    return int(np.clip(sum(1 if g[2] == team else -1 for g in before), -2, 2))


def _near_counts(frame: dict, ball) -> tuple[int, int]:
    """Çerçeve topu kazananın olayına ait: teammate=False -> kaybeden takım. Topu tutan (actor) sayılmaz."""
    own = opp = 0
    for p in frame.get("freeze_frame", []):
        if p.get("actor"):
            continue
        if np.hypot(p["location"][0] - ball[0], p["location"][1] - ball[1]) <= NEAR:
            if p.get("teammate"):
                opp += 1
            else:
                own += 1
    return own, opp


def _pc_near(frame: dict, ball) -> float:
    """Kaybeden takımın (çerçevede teammate=False) topun NEAR yarda çevresindeki ortalama hızsız alan kontrolü."""
    from src.futbol.geometry import frame_control
    from src.futbol.pitch_control import disk_points

    if not np.isfinite(np.asarray(ball, float)).all():
        return float("nan")
    pts = disk_points(np.asarray(ball, float), radius=NEAR, step=3.0)
    return float(frame_control(frame, ball, pts, attackers_are_teammates=False, offside=False).mean())


def _outcome(ctrl: list[tuple[dict, str]], i: int, loser: str, winner: str,
             t0: float) -> tuple[float, int, str, str | None]:
    """ctrl[i] kaybın olduğu kontrol olayı. (T, olay, sansür nedeni, duran topu kullanan taraf)."""
    period = ctrl[i][0]["period"]
    last = ctrl[i][0]
    for e, tm in ctrl[i:]:
        if e["period"] != period:
            break
        if tm == winner and e["type"]["name"] == "Shot":
            return event_seconds(e) - t0, 0, "shot", None
        if e is not ctrl[i][0] and _is_restart(e):
            return event_seconds(last) - t0, 0, "stoppage", ("loser" if tm == loser else "winner")
        if tm == loser:
            return event_seconds(e) - t0, 1, "regain", None
        last = e
    return event_seconds(last) - t0, 0, "period_end", None


def find_losses(events: list[dict], frames: list[dict] | None, match_id: int) -> pd.DataFrame:
    events = sorted(events, key=lambda e: e["index"])
    goals = score_timeline(events)
    frame_by = {f["event_uuid"]: f for f in (frames or [])}
    ctrl = [(e, tm) for e in events if (tm := control_team(e))]
    pressures = [e for e in events if e["type"]["name"] == "Pressure" and e.get("counterpress")]

    rows = []
    for i in range(1, len(ctrl)):
        (prev, loser), (first, winner) = ctrl[i - 1], ctrl[i]
        if loser == winner or prev["period"] != first["period"]:
            continue
        if _is_restart(first) or prev["type"]["name"] == "Shot":
            continue
        period, t0 = first["period"], event_seconds(first)
        T, event, censor, restart_by = _outcome(ctrl, i, loser, winner, t0)
        if T > HORIZON:
            T, event, censor, restart_by = HORIZON, 0, "horizon", None

        loc = first.get("location") or [np.nan, np.nan]
        frame = frame_by.get(first["id"])
        own_near, opp_near = _near_counts(frame, loc) if frame else (0, 0)
        pc_near = _pc_near(frame, loc) if frame else np.nan
        cp = any(e["team"]["name"] == loser and e["period"] == period
                 and t0 <= event_seconds(e) <= t0 + COUNTERPRESS_WINDOW for e in pressures)
        rows.append({
            "match_id": match_id, "team": loser, "opponent": winner, "period": period, "minute": first["minute"],
            "t0": t0, "x": 120.0 - loc[0], "y": 80.0 - loc[1], "score_diff": _score_diff(goals, loser, period, t0),
            "T": max(T, 0.0), "event": event, "censor": censor, "restart_by": restart_by,
            "own_near": own_near, "opp_near": opp_near, "pc_near": pc_near,
            "has_frame": frame is not None, "counterpress": cp,
        })
    return pd.DataFrame(rows, columns=COLUMNS)


def build_loss_table(ids: list[int]) -> pd.DataFrame:
    from src.futbol.statsbomb import load_events, load_frames

    parts = [find_losses(load_events(m), load_frames(m), m) for m in ids]
    return pd.concat([p for p in parts if not p.empty], ignore_index=True)
