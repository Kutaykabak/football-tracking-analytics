import numpy as np
import pandas as pd

from src.futbol.features import BINARY, NUMERIC, Standardizer, design_matrix

TOY_PASSES = pd.DataFrame({
    "length": [20.0, 10.0], "x": [50.0, 30.0], "end_x": [70.0, 40.0], "end_y": [10.0, 40.0],
    "nearest_opp_line": [2.0, 20.0], "opp_in_lane": [1, 0], "n_visible_opp": [5, 3],
    "n_visible_team": [4, 2], "visible_area": [3000.0, 2500.0], "pc_end": [0.8, 0.3], "under_pressure": [True, False],
    "height": ["High Pass", "Ground Pass"], "body_part": ["Head", "Foot"],
})


def test_design_matrix_columns_and_dummies():
    X = design_matrix(TOY_PASSES)
    assert list(X.columns) == NUMERIC + BINARY
    assert X[["height_high", "body_head"]].iloc[0].tolist() == [1, 1]
    assert X[["height_low", "height_high", "body_head", "body_other"]].iloc[1].tolist() == [0, 0, 0, 0]
    assert X["end_y_abs"].tolist() == [30.0, 0.0] and X["length_sq"].tolist() == [400.0, 100.0]


def test_standardizer_only_numeric():
    X = design_matrix(TOY_PASSES)
    Z = Standardizer().fit(X).transform(X)
    np.testing.assert_allclose(Z["length"].to_numpy(), [1.0, -1.0])
    assert Z["height_high"].tolist() == [1, 0]


def test_design_matrix_has_pc_end():
    X = design_matrix(TOY_PASSES)
    assert "pc_end" in NUMERIC and list(X["pc_end"]) == [0.8, 0.3]
