import numpy as np
import pandas as pd

from src.futbol.pc_press import control_change, metrica_losses


def _ev(rows):
    cols = ["team", "type", "subtype", "period", "start_frame", "end_frame", "from", "to", "x0", "y0", "x1", "y1"]
    return pd.DataFrame([r + [""] * 0 for r in rows], columns=cols)


def _row(team, typ, frame, sub=""):
    return [team, typ, sub, 1, frame, frame, "1", "", 50.0, 30.0, np.nan, np.nan]


def test_losses_regained5():
    ev = _ev([_row("A", "BALL LOST", 100, "INTERCEPTION"), _row("H", "RECOVERY", 102),
              _row("A", "RECOVERY", 202),
              _row("H", "BALL LOST", 400), _row("A", "RECOVERY", 401), _row("H", "RECOVERY", 601),
              _row("A", "BALL LOST", 800), _row("H", "RECOVERY", 801), _row("H", "SET PIECE", 850, "THROW IN"),
              _row("A", "RECOVERY", 880)])
    L = metrica_losses(ev)
    assert list(L.columns) == ["period", "t0_frame", "loser", "regained5", "t_regain"]
    assert L.t_regain.iloc[0] == 4.0 and L.t_regain.iloc[1:].isna().all()
    assert list(L.t0_frame) == [102, 401, 801]
    assert list(L.loser) == ["A", "H", "A"]
    assert list(L.regained5) == [1, 0, 0]


def _tr(n=60, period_split=None):
    periods = np.ones(n, int) if period_split is None else np.r_[np.ones(period_split, int), np.full(n - period_split, 2)]
    tr = pd.DataFrame({"period": periods, "time": np.arange(n) * 0.04, "ball_x": 50.0, "ball_y": 34.0,
                       "H_1_x": 5.0, "H_1_y": 34.0, "H_2_x": 55.0, "H_2_y": 34.0,
                       "A_1_x": 100.0, "A_1_y": 34.0, "A_2_x": np.linspace(70, 52, n), "A_2_y": 34.0},
                      index=pd.Index(np.arange(1, n + 1), name="frame"))
    for c in [c for c in tr.columns if c[:2] in ("H_", "A_")]:
        tr[c[:-2] + "_v" + c[-1]] = 0.0
    return tr


def test_control_change_positive_when_loser_closes_in():
    loss = pd.Series({"period": 1, "t0_frame": 1, "loser": "A", "regained5": 1})
    d = control_change(_tr(), loss, {"H": "H_1", "A": "A_1"}, seconds=2.0)
    assert d is not None and d > 0.1


def test_control_change_none_at_period_end():
    loss = pd.Series({"period": 1, "t0_frame": 20, "loser": "A", "regained5": 0})
    assert control_change(_tr(period_split=40), loss, {"H": "H_1", "A": "A_1"}, seconds=2.0) is None
