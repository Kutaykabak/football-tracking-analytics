"""Açık oyun paslarını 360 çerçeveleriyle birleştirip tablo yapar."""
from __future__ import annotations

import math

import pandas as pd

SET_PIECES = {"Corner", "Free Kick", "Goal Kick", "Kick Off", "Throw-in"}
_FAIL = {"Incomplete", "Out"}
_EXCLUDED = {"Pass Offside", "Unknown", "Injury Clearance"}

COLUMNS = ["match_id", "event_id", "team", "player_id", "player", "x", "y", "end_x", "end_y",
           "length", "angle", "height", "body_part", "under_pressure", "success", "actor_gap",
           "nearest_opp_line", "opp_in_lane", "n_visible_opp", "n_visible_team", "visible_area", "pc_end"]


def classify_outcome(pass_obj: dict) -> int | None:
    name = pass_obj.get("outcome", {}).get("name")
    if name is None:
        return 1
    if name in _FAIL:
        return 0
    if name in _EXCLUDED:
        return None
    raise ValueError(f"Bilinmeyen pas sonucu: {name}")


def is_open_play(pass_obj: dict) -> bool:
    return pass_obj.get("type", {}).get("name") not in SET_PIECES


def _body_part(pass_obj: dict) -> str:
    name = pass_obj.get("body_part", {}).get("name")
    if name in ("Right Foot", "Left Foot"):
        return "Foot"
    if name == "Head":
        return "Head"
    return "Other"


def _actor_gap(frame: dict, loc: list[float]) -> float:
    for p in frame.get("freeze_frame", []):
        if p.get("actor"):
            return math.dist(p["location"], loc)
    return float("nan")


def _extra_columns(frame: dict, start, end) -> dict:
    from src.futbol.geometry import pass_geometry

    return pass_geometry(frame, start, end)


def build_pass_rows(events: list[dict], frames: list[dict] | None, match_id: int) -> pd.DataFrame:
    if not frames:
        return pd.DataFrame(columns=COLUMNS)
    by_event = {f["event_uuid"]: f for f in frames}
    rows = []
    for e in events:
        if e["type"]["name"] != "Pass":
            continue
        p = e["pass"]
        if not is_open_play(p):
            continue
        success = classify_outcome(p)
        frame = by_event.get(e["id"])
        if success is None or frame is None:
            continue
        x, y = e["location"]
        ex, ey = p["end_location"][:2]
        row = {
            "match_id": match_id, "event_id": e["id"], "team": e["team"]["name"],
            "player_id": e["player"]["id"], "player": e["player"]["name"],
            "x": x, "y": y, "end_x": ex, "end_y": ey,
            "length": p["length"], "angle": p["angle"], "height": p["height"]["name"],
            "body_part": _body_part(p), "under_pressure": bool(e.get("under_pressure", False)),
            "success": success, "actor_gap": _actor_gap(frame, e["location"]),
        }
        row.update(_extra_columns(frame, (x, y), (ex, ey)))
        rows.append(row)
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=COLUMNS)


def build_pass_table(ids: list[int]) -> pd.DataFrame:
    from src.futbol.statsbomb import load_events, load_frames

    parts = [build_pass_rows(load_events(m), load_frames(m), m) for m in ids]
    parts = [p for p in parts if not p.empty]
    return pd.concat(parts, ignore_index=True)
