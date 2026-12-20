import pandas as pd

from src.futbol.passes import build_pass_rows, classify_outcome, is_open_play


def _pass(eid, loc, end, ptype=None, outcome=None, body="Right Foot", pressure=None):
    p = {"length": 10.0, "angle": 0.0, "height": {"name": "Ground Pass"},
         "end_location": end, "body_part": {"name": body}}
    if ptype:
        p["type"] = {"name": ptype}
    if outcome:
        p["outcome"] = {"name": outcome}
    e = {"id": eid, "type": {"name": "Pass"}, "team": {"id": 1, "name": "A"},
         "player": {"id": 7, "name": "Ali"}, "location": loc, "pass": p}
    if pressure:
        e["under_pressure"] = True
    return e


EVENTS = [
    _pass("p1", [50.0, 40.0], [60.0, 40.0]),
    _pass("c1", [120.0, 0.1], [110.0, 40.0], ptype="Corner"),
    _pass("p2", [30.0, 30.0], [40.0, 30.0], outcome="Incomplete"),
    {"id": "s1", "type": {"name": "Shot"}, "location": [100.0, 40.0]},
]
FRAMES = [
    {"event_uuid": "p1", "visible_area": [0, 0, 120, 0, 120, 80, 0, 80],
     "freeze_frame": [
         {"teammate": True, "actor": True, "keeper": False, "location": [50.5, 40.2]},
         {"teammate": False, "actor": False, "keeper": False, "location": [55.0, 42.0]},
     ]},
    {"event_uuid": "c1", "visible_area": [0, 0, 1, 0, 1, 1], "freeze_frame": []},
]


def test_classify_outcome():
    assert classify_outcome({}) == 1
    assert classify_outcome({"outcome": {"name": "Incomplete"}}) == 0
    assert classify_outcome({"outcome": {"name": "Out"}}) == 0
    assert classify_outcome({"outcome": {"name": "Pass Offside"}}) is None
    assert classify_outcome({"outcome": {"name": "Unknown"}}) is None
    assert classify_outcome({"outcome": {"name": "Injury Clearance"}}) is None


def test_is_open_play():
    assert is_open_play({}) is True
    assert is_open_play({"type": {"name": "Recovery"}}) is True
    assert is_open_play({"type": {"name": "Throw-in"}}) is False


def test_rows_keep_only_open_play_passes_with_frame():
    df = build_pass_rows(EVENTS, FRAMES, match_id=1)
    assert list(df["event_id"]) == ["p1"]
    assert df.loc[0, "success"] == 1 and df.loc[0, "body_part"] == "Foot"
    assert df.loc[0, "match_id"] == 1 and df.loc[0, "under_pressure"] == False  # noqa: E712


def test_missing_body_part_maps_to_other():
    ev = [_pass("p1", [50.0, 40.0], [60.0, 40.0], body=None)]
    ev[0]["pass"].pop("body_part")
    assert build_pass_rows(ev, FRAMES, 1).loc[0, "body_part"] == "Other"


def test_none_frames_gives_empty_table():
    assert build_pass_rows(EVENTS, None, match_id=1).empty


def test_actor_matches_event_location():
    df = build_pass_rows(EVENTS, FRAMES, match_id=1)
    assert df.loc[0, "actor_gap"] < 2.0


def test_rows_include_geometry_columns():
    df = build_pass_rows(EVENTS, FRAMES, match_id=1)
    for col in ["nearest_opp_line", "opp_in_lane", "n_visible_opp", "n_visible_team", "visible_area"]:
        assert col in df.columns
    assert df.loc[0, "n_visible_opp"] == 1 and df.loc[0, "opp_in_lane"] == 1
