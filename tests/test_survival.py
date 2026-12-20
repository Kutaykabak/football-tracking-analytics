import numpy as np
import pandas as pd
import pytest

from src.futbol.survival import kaplan_meier, person_period, regain_within


def test_kaplan_meier_textbook():
    T = np.array([1, 2, 2, 3, 4.])
    E = np.array([1, 1, 0, 1, 0])
    S = kaplan_meier(T, E, np.array([0, 1, 2, 3, 4.]))
    np.testing.assert_allclose(S, [1, 0.8, 0.6, 0.3, 0.3])


def test_kaplan_meier_no_events_stays_one():
    S = kaplan_meier(np.array([1., 2.]), np.array([0, 0]), np.array([0, 5.]))
    np.testing.assert_allclose(S, [1, 1])


def test_regain_within_counts_censored_as_no():
    df = pd.DataFrame({"T": [2, 4, 6, 3.], "event": [1, 0, 1, 1]})
    assert regain_within(df, 5) == 0.5


def test_person_period_rows_and_labels():
    df = pd.DataFrame({"T": [2.5, 1.0, 0.0], "event": [1, 0, 1], "team": ["A", "B", "C"]})
    pp = person_period(df)
    assert pp.groupby("loss_id").size().tolist() == [3, 1, 1]
    assert pp.groupby("loss_id")["y"].sum().tolist() == [1, 0, 1]
    assert pp[pp.loss_id == 0]["y"].tolist() == [0, 0, 1]
    assert pp[pp.loss_id == 0]["bin"].tolist() == [0, 1, 2]
    assert (pp.team.groupby(pp.loss_id).first().tolist()) == ["A", "B", "C"]


def test_person_period_horizon_censored_has_twenty_bins():
    pp = person_period(pd.DataFrame({"T": [20.0], "event": [0]}))
    assert len(pp) == 20 and pp.y.sum() == 0 and pp.bin.max() == 19
