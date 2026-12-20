import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from src.futbol import plots  # noqa: E402


def _texts(fig):
    out = []
    for ax in fig.axes:
        out += [ax.get_title(), ax.get_title("left"), ax.get_xlabel(), ax.get_ylabel()]
    out += [t.get_text() for t in fig.texts]
    return " ".join(out)


CAL = {"logistic": pd.DataFrame({"p_mean": [0.2, 0.8], "y_mean": [0.25, 0.75], "n": [10, 10]})}
COEF = pd.DataFrame({"name": ["length", "x"], "mean": [-0.5, 0.2], "hdi_low": [-0.6, 0.1], "hdi_high": [-0.4, 0.3]})
EV = pd.DataFrame({"end_x": [10.0, 110.0], "end_y": [10.0, 40.0], "ev": [-0.01, 0.05]})
PASSERS = pd.DataFrame({"player": ["A", "B"], "team": ["X", "Y"], "mean": [0.3, -0.1],
                        "hdi_low": [0.1, -0.3], "hdi_high": [0.5, 0.1]})
FRAME = {"freeze_frame": [{"teammate": True, "actor": True, "keeper": False, "location": [50, 40]},
                          {"teammate": False, "actor": False, "keeper": True, "location": [118, 40]}],
         "visible_area": [30, 0, 90, 0, 90, 80, 30, 80]}
ROW = pd.Series({"x": 50.0, "y": 40.0, "end_x": 70.0, "end_y": 30.0, "player": "A", "success": 1})

CALLS = {
    "calibration_plot": lambda lang: plots.calibration_plot(CAL, lang),
    "coef_forest": lambda lang: plots.coef_forest(COEF, lang),
    "ev_map": lambda lang: plots.ev_map(EV, lang=lang),
    "passer_forest": lambda lang: plots.passer_forest(PASSERS, top=20, lang=lang),
    "freeze_frame_plot": lambda lang: plots.freeze_frame_plot(FRAME, ROW, 0.8, lang),
}


@pytest.mark.parametrize("name", list(CALLS))
def test_plot_returns_figure_with_language_specific_labels(name):
    tr, en = CALLS[name]("tr"), CALLS[name]("en")
    assert isinstance(tr, Figure) and isinstance(en, Figure)
    assert _texts(tr) != _texts(en)


def test_xt_map_languages():
    g = np.zeros((16, 12))
    g[15, 6] = 0.3
    tr, en = plots.xt_map(g, "tr"), plots.xt_map(g, "en")
    assert isinstance(tr, Figure) and _texts(tr) != _texts(en)


def test_heatmaps_draw_pitch_lines_above_cells():
    g = np.zeros((16, 12))
    for fig in (plots.xt_map(g, "tr"), plots.ev_map(EV, lang="tr")):
        ax = fig.axes[0]
        mesh_z = max(c.get_zorder() for c in ax.collections)
        line_z = max(l.get_zorder() for l in ax.lines)
        assert line_z > mesh_z
