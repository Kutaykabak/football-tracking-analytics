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


from types import SimpleNamespace  # noqa: E402

KM = {"all": (np.array([0, 5, 10.]), np.array([0, .2, .4])),
      "Spain": (np.array([0, 5, 10.]), np.array([0, .3, .5]))}
LOSSES = pd.DataFrame({"x": np.repeat([10.0, 100.0], 40), "y": np.repeat([10.0, 40.0], 40),
                       "T": np.tile([2.0, 8.0], 40), "event": np.ones(80, int)})
TEAMS = pd.DataFrame({"team": ["Spain", "Turkey", "Wales"], "mean_press": [0.3, 0.0, -0.2],
                      "hdi_low_press": [0.1, -0.2, -0.4], "hdi_high_press": [0.5, 0.2, 0.0]})
IDATA = {"posterior": {"gamma": SimpleNamespace(values=np.random.default_rng(0).normal(-2, .1, (2, 30, 20)))}}

CALLS2 = {
    "km_plot": lambda lang: plots.km_plot(KM, lang),
    "regain_map": lambda lang: plots.regain_map(LOSSES, lang),
    "team_forest": lambda lang: plots.team_forest(TEAMS, "press", lang),
    "hazard_baseline_plot": lambda lang: plots.hazard_baseline_plot(IDATA, lang),
}


@pytest.mark.parametrize("name", list(CALLS2))
def test_part2_plots_bilingual(name):
    tr, en = CALLS2[name]("tr"), CALLS2[name]("en")
    assert isinstance(tr, Figure) and isinstance(en, Figure)
    assert _texts(tr) != _texts(en)


def _metrica_tr(n=60):
    tr = pd.DataFrame({"period": np.ones(n, int), "time": np.arange(n) * 0.04, "ball_x": 50.0, "ball_y": 34.0,
                       "H_1_x": 5.0, "H_1_y": 34.0, "H_2_x": 55.0, "H_2_y": 34.0,
                       "A_1_x": 100.0, "A_1_y": 34.0, "A_2_x": np.linspace(70, 52, n), "A_2_y": 34.0},
                      index=pd.Index(np.arange(1, n + 1), name="frame"))
    for c in [c for c in tr.columns if c[:2] in ("H_", "A_")]:
        tr[c[:-2] + "_v" + c[-1]] = 1.0
    return tr


PCTAB = pd.DataFrame({"model": ["const", "pc_vel", "pc_novel", "pc_window", "novel-vel", "window-novel", "window-vel"],
                      "log_loss": [0.47, 0.21, 0.25, 0.32, np.nan, np.nan, np.nan],
                      "brier": [0.15, 0.06, 0.07, 0.1, np.nan, np.nan, np.nan],
                      "auc": [0.5, 0.96, 0.94, 0.9, np.nan, np.nan, np.nan],
                      "diff": [np.nan] * 4 + [0.04, 0.06, 0.1], "lo": [np.nan] * 4 + [0.03, 0.05, 0.08],
                      "hi": [np.nan] * 4 + [0.05, 0.08, 0.12]})
KEEP = {"H": "H_1", "A": "A_1"}
LOSS = pd.Series({"period": 1, "t0_frame": 1, "loser": "A", "regained5": 1})

CALLS3 = {
    "pitch_control_map": lambda lang: plots.pitch_control_map(_metrica_tr(), 1, KEEP, "H", lang),
    "pc_comparison_plot": lambda lang: plots.pc_comparison_plot(PCTAB, lang),
    "press_example_plot": lambda lang: plots.press_example_plot(_metrica_tr(), LOSS, KEEP, lang),
}


@pytest.mark.parametrize("name", list(CALLS3))
def test_part3_plots_bilingual(name):
    tr, en = CALLS3[name]("tr"), CALLS3[name]("en")
    assert isinstance(tr, Figure) and isinstance(en, Figure)
    assert _texts(tr) != _texts(en)


def test_feature_labels_cover_pc_end():
    assert "pc_end" in plots.LABELS["tr"]["features"] and "pc_end" in plots.LABELS["en"]["features"]


def _cv_err():
    rng = np.random.default_rng(0)
    rows = []
    for sc in ("A", "B"):
        for i in range(200):
            m = i % 7 != 0
            rows.append({"scenario": sc, "clip": f"c{i % 5}", "frame": i, "matched": m,
                         "e_along": rng.normal(0, 0.5) if m else np.nan, "e_depth": rng.normal(0.3, 1) if m else np.nan,
                         "depth_bin": i % 3})
    return pd.DataFrame(rows)


def _cv_summary():
    rows = []
    for sc in ("A", "B", "C", "A_coco", "B_coco"):
        for met, v in (("median_error_m", 0.8), ("miss_rate", 0.1), ("wrong_team", 0.05), ("fp_rate", 0.08),
                       ("calib_fail", 0.1)):
            rows.append({"scenario": sc, "metric": met, "value": v, "lo": v * 0.8, "hi": v * 1.2})
    return pd.DataFrame(rows)


def _cv_depth():
    rows = []
    for sc in ("A", "B", "C"):
        for b in range(3):
            for met, v in (("median_error_m", 0.5 + b), ("miss_rate", 0.1 * (b + 1))):
                rows.append({"scenario": sc, "metric": met, "value": v, "lo": v * 0.8, "hi": v * 1.2, "depth_bin": b})
    return pd.DataFrame(rows)


def _cv_prop():
    rows = []
    for sc in ("A", "B"):
        for meas, v in (("hgb_mean_abs_dp", 0.02), ("logistic_mean_abs_dp", 0.015), ("hgb_logloss_change", 0.01),
                        ("logistic_logloss_change", 0.008), ("rank_spearman", 0.9), ("rank_top20_overlap", 0.7)):
            rows.append({"scenario": sc, "measure": meas, "mean": v, "mc_se": v / 20, "min": v * 0.9, "max": v * 1.1})
    return pd.DataFrame(rows)


def _ff():
    return {"visible_area": [30, 0, 70, 0, 100, 80, 0, 80, 30, 0],
            "freeze_frame": [{"teammate": True, "actor": True, "keeper": False, "location": [50, 40]},
                             {"teammate": True, "actor": False, "keeper": False, "location": [60, 30]},
                             {"teammate": False, "actor": False, "keeper": False, "location": [65, 45]}]}


CALLS4 = {
    "cv_error_hist": lambda lang: plots.cv_error_hist(_cv_err(), lang),
    "cv_error_by_depth": lambda lang: plots.cv_error_by_depth(_cv_depth(), lang),
    "cv_budget": lambda lang: plots.cv_budget(_cv_summary(), lang),
    "noisy_frame_example": lambda lang: plots.noisy_frame_example(_ff(), _ff(), lang),
    "propagation_plot": lambda lang: plots.propagation_plot(_cv_prop(), lang),
}


@pytest.mark.parametrize("name", list(CALLS4))
def test_part4_plots(name):
    tr, en = CALLS4[name]("tr"), CALLS4[name]("en")
    assert isinstance(tr, Figure) and isinstance(en, Figure)
    assert _texts(tr) != _texts(en)
    for fig in (tr, en):
        assert all(ax.get_title() or ax.get_title(loc="left") or ax.get_xlabel() or ax.get_ylabel() for ax in fig.axes
                   if ax.get_visible()
                   and ax.get_label() != "<colorbar>")
