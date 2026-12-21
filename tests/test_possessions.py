import pytest

from src.futbol.possessions import control_team, event_seconds, find_losses, score_timeline

_IDX = [0]


def _ev(eid, period, t, team, etype, loc=(60.0, 40.0), poss=1, **extra):
    _IDX[0] += 1
    m, s = divmod(t, 60)
    e = {
        "id": eid, "index": _IDX[0], "period": period,
        "timestamp": f"00:{int(m):02d}:{s:06.3f}", "minute": int(m) + (45 if period == 2 else 0),
        "possession": poss, "possession_team": {"name": team}, "team": {"name": team},
        "type": {"name": etype}, "play_pattern": {"name": "Regular Play"}, "location": list(loc),
    }
    e.update(extra)
    return e


def _pass(eid, period, t, team, ptype=None, **kw):
    p = {"end_location": [70.0, 40.0]}
    if ptype:
        p["type"] = {"name": ptype}
    return _ev(eid, period, t, team, "Pass", **{"pass": p}, **kw)


WON = {"interception": {"outcome": {"name": "Won"}}}

EVENTS_REGAIN = [
    _pass("a1", 1, 5, "A"),
    _ev("a2", 1, 8, "A", "Dispossessed"),
    _ev("b1", 1, 10, "B", "Ball Recovery", loc=(30.0, 20.0)),
    _pass("b2", 1, 11, "B"),
    _ev("a3", 1, 13.5, "A", "Ball Recovery"),
    _pass("a4", 1, 15, "A"),
]
EVENTS_SAME_POSSESSION = [   # StatsBomb aynı possession'da tutuyor ama kontrol el değiştiriyor
    _pass("a1", 1, 5, "A", poss=1),
    _ev("b1", 1, 10, "B", "Interception", poss=1, **WON),
    _ev("a2", 1, 11.5, "A", "Ball Recovery", poss=1),
]
EVENTS_THROW_IN = [
    _pass("a1", 1, 5, "A"),
    _pass("b1", 1, 10, "B", ptype="Throw-in"),
]
EVENTS_STOPPAGE = [
    _pass("a1", 1, 5, "A"),
    _ev("b1", 1, 10, "B", "Ball Recovery"),
    _pass("b2", 1, 12, "B"),
    _pass("a2", 1, 20, "A", ptype="Throw-in"),
]
EVENTS_LONG = [
    _pass("a1", 1, 5, "A"),
    _ev("b1", 1, 10, "B", "Ball Recovery"),
    _pass("b2", 1, 38, "B"),
    _ev("a2", 1, 40, "A", "Interception", **WON),
]
EVENTS_HALFTIME = [
    _pass("a1", 1, 2700, "A"),
    _ev("b1", 1, 2705, "B", "Ball Recovery"),
    _pass("a2", 2, 1, "A"),
]
EVENTS_SAME_TEAM = [
    _pass("a1", 1, 5, "A"),
    _pass("a2", 1, 9, "A"),
]
EVENTS_SHOT = [
    _pass("a1", 1, 5, "A"),
    _ev("a2", 1, 7, "A", "Shot", shot={"outcome": {"name": "Saved"}}),
    _pass("b1", 1, 9, "B"),
]
EVENTS_OPP_SHOT = [
    _pass("a1", 1, 5, "A"),
    _ev("b1", 1, 10, "B", "Ball Recovery"),
    _ev("b2", 1, 13, "B", "Shot", shot={"outcome": {"name": "Blocked"}}),
    _ev("a2", 1, 14, "A", "Ball Recovery"),
]
EVENTS_OWN_GOAL = [   # B kendi kalesine atıyor -> A 1-0 önde, santrayı B yapıyor
    _ev("o1", 1, 5, "B", "Own Goal Against"),
    _ev("o2", 1, 5, "A", "Own Goal For"),
    _pass("b0", 1, 60, "B", ptype="Kick Off"),
    _ev("a1", 1, 62, "A", "Ball Recovery"),
    _pass("a2", 1, 63, "A"),
    _ev("b1", 1, 65, "B", "Ball Recovery"),
]
EVENTS_KICKOFF_START = [
    _pass("a1", 1, 5, "A"),
    _pass("b1", 1, 30, "B", ptype="Kick Off"),
]
EVENTS_FOUL_TO_WINNER = [
    _pass("a1", 1, 5, "A"),
    _ev("b1", 1, 10, "B", "Ball Recovery"),
    _pass("b2", 1, 15, "B", ptype="Free Kick"),
]
EVENTS_COUNTERPRESS = EVENTS_REGAIN[:3] + [
    _ev("p1", 1, 11.5, "A", "Pressure", counterpress=True),
] + EVENTS_REGAIN[3:]


def _row(df, team):
    return df[df.team == team].iloc[0]


def test_event_seconds():
    assert event_seconds({"timestamp": "00:01:02.500"}) == pytest.approx(62.5)


def test_control_team_rules():
    assert control_team(_pass("x", 1, 1, "A")) == "A"
    assert control_team(_ev("x", 1, 1, "A", "Dispossessed")) is None
    assert control_team(_ev("x", 1, 1, "A", "Interception", interception={"outcome": {"name": "Lost In Play"}})) is None
    assert control_team(_ev("x", 1, 1, "A", "Ball Recovery", ball_recovery={"recovery_failure": True})) is None
    assert control_team(_ev("x", 1, 1, "A", "Ball Receipt*", ball_receipt={"outcome": {"name": "Incomplete"}})) is None
    assert control_team(_ev("x", 1, 1, "A", "Goal Keeper",
                            goalkeeper={"type": {"name": "Collected"}, "outcome": {"name": "Success"}})) == "A"


def test_score_timeline_own_goal_credits_opponent():
    assert score_timeline(EVENTS_OWN_GOAL) == [(1, 5.0, "A")]


def test_simple_loss_and_regain():
    df = find_losses(EVENTS_REGAIN, None, 1)
    assert len(df) == 2
    a = _row(df, "A")
    assert a.event == 1 and a.censor == "regain" and a["T"] == pytest.approx(3.5)
    assert a.opponent == "B" and a.t0 == pytest.approx(10.0)
    b = _row(df, "B")
    assert b.event == 0 and b.censor == "period_end" and b["T"] == pytest.approx(1.5)


def test_switch_inside_same_statsbomb_possession_counts():
    a = _row(find_losses(EVENTS_SAME_POSSESSION, None, 1), "A")
    assert a.event == 1 and a["T"] == pytest.approx(1.5)


def test_set_piece_start_is_not_a_loss():
    df = find_losses(EVENTS_THROW_IN, None, 1)
    assert (df.team == "A").sum() == 0


def test_stoppage_censors():
    df = find_losses(EVENTS_STOPPAGE, None, 1)
    a = _row(df, "A")
    assert a.event == 0 and a.censor == "stoppage" and a["T"] == pytest.approx(2.0)
    assert (df.team == "B").sum() == 0   # A'nın taçla başlaması B için kayıp değil


def test_horizon_caps_time():
    a = _row(find_losses(EVENTS_LONG, None, 1), "A")
    assert a["T"] == 20.0 and a.event == 0 and a.censor == "horizon"


def test_period_change_breaks_chain():
    df = find_losses(EVENTS_HALFTIME, None, 1)
    a = _row(df, "A")
    assert a.event == 0 and a.censor == "period_end"
    assert (df.team == "B").sum() == 0


def test_same_team_events_are_not_loss():
    assert find_losses(EVENTS_SAME_TEAM, None, 1).empty


def test_shot_ending_is_not_a_loss():
    df = find_losses(EVENTS_SHOT, None, 1)
    assert (df.team == "A").sum() == 0


def test_opponent_shot_censors_even_if_ball_recovered():
    a = _row(find_losses(EVENTS_OPP_SHOT, None, 1), "A")
    assert a.event == 0 and a.censor == "shot" and a["T"] == pytest.approx(3.0)


def test_score_diff_with_own_goal():
    df = find_losses(EVENTS_OWN_GOAL, None, 1)
    assert _row(df, "A").score_diff == 1 and _row(df, "B").score_diff == -1


def test_kick_off_is_not_a_loss_start():
    assert find_losses(EVENTS_KICKOFF_START, None, 1).empty


def test_stoppage_records_who_restarts():
    a = _row(find_losses(EVENTS_STOPPAGE, None, 1), "A")
    assert a.censor == "stoppage" and a.restart_by == "loser"
    b = _row(find_losses(EVENTS_FOUL_TO_WINNER, None, 1), "A")
    assert b.censor == "stoppage" and b.restart_by == "winner" and b["T"] == pytest.approx(0.0)
    r = _row(find_losses(EVENTS_REGAIN, None, 1), "A")
    assert r.restart_by is None


def test_counterpress_flag_within_five_seconds():
    assert _row(find_losses(EVENTS_COUNTERPRESS, None, 1), "A").counterpress
    assert not _row(find_losses(EVENTS_REGAIN, None, 1), "A").counterpress


def test_location_flipped_to_losing_team_and_near_counts():
    frames = [{"event_uuid": "b1", "visible_area": [0, 0, 120, 0, 120, 80, 0, 80], "freeze_frame": [
        {"teammate": True, "actor": True, "keeper": False, "location": [30, 20]},
        {"teammate": False, "actor": False, "keeper": False, "location": [33, 24]},
        {"teammate": False, "actor": False, "keeper": False, "location": [60, 60]},
        {"teammate": True, "actor": False, "keeper": False, "location": [25, 20]},
    ]}]
    df = find_losses(EVENTS_REGAIN, frames, 1)
    a = _row(df, "A")
    assert (a.x, a.y) == (90.0, 60.0) and a.own_near == 1 and a.opp_near == 1 and a.has_frame
    assert not _row(df, "B").has_frame


def _frame_b1(players):
    return [{"event_uuid": "b1", "visible_area": [0, 0, 120, 0, 120, 80, 0, 80], "freeze_frame": [
        {"teammate": t, "actor": a, "keeper": False, "location": list(loc)} for t, a, loc in players]}]


def test_pc_near_loser_crowding():
    # çerçeve topu kazanan B'nin olayına ait: teammate=False = kaybeden A
    crowd = _frame_b1([(True, True, (30, 20)), (False, False, (32, 22)), (False, False, (28, 18)),
                       (False, False, (33, 17)), (True, False, (60, 60))])
    alone = _frame_b1([(True, True, (30, 20)), (True, False, (32, 22)), (True, False, (28, 18)),
                       (False, False, (33, 17)), (False, False, (60, 60))])
    assert _row(find_losses(EVENTS_REGAIN, crowd, 1), "A").pc_near > 0.5
    assert _row(find_losses(EVENTS_REGAIN, alone, 1), "A").pc_near < 0.5


def test_pc_near_nan_without_frame():
    import math
    assert math.isnan(_row(find_losses(EVENTS_REGAIN, None, 1), "A").pc_near)
