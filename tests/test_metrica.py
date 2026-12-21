from pathlib import Path

import numpy as np
import pytest

from src.futbol.metrica import read_events_csv, read_tracking_csv

FIX = Path(__file__).parent / "fixtures"


@pytest.fixture
def tr():
    return read_tracking_csv(FIX / "metrica_tracking.csv", "H")


def test_tracking_columns_and_units(tr):
    assert list(tr.columns) == ["period", "time", "H_11_x", "H_11_y", "H_1_x", "H_1_y", "ball_x", "ball_y"]
    assert tr.index.name == "frame" and list(tr.index) == [1, 2, 3, 4, 5]
    assert tr.loc[1, "H_11_x"] == pytest.approx(52.5) and tr.loc[1, "H_11_y"] == pytest.approx(34.0)
    assert tr.loc[1, "ball_x"] == pytest.approx(0.0) and tr.loc[1, "ball_y"] == pytest.approx(68.0)
    assert list(tr.period) == [1, 1, 1, 2, 2]


def test_tracking_keeps_nan_for_absent_player(tr):
    assert tr.loc[[1, 2], "H_1_x"].isna().all()
    assert np.isfinite(tr.loc[3, "H_1_x"])


def test_events_schema():
    ev = read_events_csv(FIX / "metrica_events.csv")
    assert list(ev.columns) == ["team", "type", "subtype", "period", "start_frame", "end_frame", "from", "to",
                                "x0", "y0", "x1", "y1"]
    assert set(ev.team) == {"H", "A"}
    assert ev.loc[1, "x0"] == pytest.approx(0.45 * 105)
    assert ev.loc[1, "y0"] == pytest.approx((1 - 0.39) * 68)
    assert ev.loc[1, "subtype"] == ""
