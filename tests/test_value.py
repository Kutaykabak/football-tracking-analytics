import numpy as np
import pandas as pd
import pytest

from src.futbol.value import expected_value, passer_table, realized_value
from src.futbol.xt import GRID


def _grid():
    g = np.zeros(GRID)
    g[15, 6] = 0.3
    return g


def test_expected_value_certain_success_is_delta_xt():
    ev = expected_value(np.array([1.0]), np.array([3.]), np.array([3.]), np.array([115.]), np.array([40.]), _grid())
    assert ev[0] == pytest.approx(0.3)


def test_expected_value_certain_failure_is_minus_opponent_xt():
    ev = expected_value(np.array([0.0]), np.array([50.]), np.array([40.]), np.array([5.]), np.array([40.]), _grid())
    assert ev[0] == pytest.approx(-0.3)


def test_failure_also_loses_start_value():
    g = _grid()
    g[13, 6] = 0.1   # başlangıç (100, 40) değerli bölge
    ev = expected_value(np.array([0.0]), np.array([100.]), np.array([40.]), np.array([5.]), np.array([40.]), g)
    assert ev[0] == pytest.approx(-0.1 - 0.3)
    r = realized_value(np.array([0]), np.array([100.]), np.array([40.]), np.array([5.]), np.array([40.]), g)
    assert r[0] == pytest.approx(-0.4)


def test_realized_value_success_and_failure():
    r = realized_value(np.array([1, 0]), np.array([3., 50.]), np.array([3., 40.]),
                       np.array([115., 5.]), np.array([40., 40.]), _grid())
    np.testing.assert_allclose(r, [0.3, -0.3])


TOY_VALUES = pd.DataFrame({
    "player": ["A", "A", "A", "B", "B"], "team": ["X", "X", "X", "Y", "Y"],
    "ev": [0.01, 0.02, 0.03, 0.05, 0.05], "realized": [0.02, 0.02, 0.05, 0.0, 0.1],
})


def test_passer_table_min_passes_filter():
    t = passer_table(TOY_VALUES, min_passes=3)
    assert t["player"].tolist() == ["A"]
    assert t.loc[0, "n"] == 3
    assert t.loc[0, "ev_per_100"] == pytest.approx(2.0)
    assert t.loc[0, "added_per_100"] == pytest.approx(1.0)


def test_passer_table_merges_effects_and_sorts_by_mean():
    eff = pd.DataFrame({"player": ["A", "B"], "mean": [-0.1, 0.2], "hdi_low": [-0.2, 0.1], "hdi_high": [0.0, 0.3]})
    t = passer_table(TOY_VALUES, eff, min_passes=2)
    assert t["player"].tolist() == ["B", "A"] and "hdi_low" in t.columns
