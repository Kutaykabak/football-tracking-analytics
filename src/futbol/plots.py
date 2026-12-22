"""İki dilli grafikler. Her fonksiyon matplotlib Figure döner."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from mplsoccer import Pitch

from src.futbol.xt import GRID

# Referans palet (dataviz): sıra sabit
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRIDLINE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
SURFACE = "#fcfcfb"
MODEL_COLORS = {"logistic": BLUE, "hgb": ORANGE, "bayes": AQUA}
DIVERGING = LinearSegmentedColormap.from_list("rb", ["#e34948", "#f0efec", "#2a78d6"])

LABELS = {
    "tr": {
        "cal_title": "Kalibrasyon: tahmin edilen ve gerçekleşen başarı",
        "cal_x": "Tahmin edilen başarı olasılığı", "cal_y": "Gerçekleşen başarı oranı",
        "ideal": "Mükemmel kalibrasyon",
        "coef_title": "Pas başarısına etkiler (logit, %90 HDI)", "coef_x": "Standart sapma başına etki (logit)",
        "ev_title": "Pasın gittiği yere göre ortalama beklenen değer (xT)",
        "ev_cbar": "Ortalama beklenen değer",
        "xt_title": "Beklenen tehdit (xT): topun bu bölgede olmasının değeri", "xt_cbar": "xT",
        "pf_title": "Pasör etkisi: beklenenden ne kadar isabetli (logit, %90 HDI)",
        "pf_x": "Oyuncu etkisi (logit)",
        "ff_title": "{player}: başarı olasılığı %{p:.0f}",
        "ff_team": "Takım arkadaşı", "ff_opp": "Rakip", "ff_area": "Kameranın gördüğü alan",
        "models": {"logistic": "Lojistik", "hgb": "Gradyan artırma", "bayes": "Bayesçi hiyerarşik"},
        "features": {
            "length": "Pas uzunluğu", "length_sq": "Pas uzunluğu²", "x": "Başlangıç x",
            "end_x": "Bitiş x", "end_y_abs": "Bitişin sahanın boyuna ekseninden uzaklığı",
            "nearest_opp_line": "Pas çizgisine en yakın rakip", "opp_in_lane": "Pas yolundaki rakip",
            "n_visible_opp": "Görünür rakip sayısı", "n_visible_team": "Görünür takım arkadaşı",
            "visible_area": "Görünür alan", "under_pressure": "Baskı altında",
            "height_low": "Alçak pas", "height_high": "Yüksek pas", "body_head": "Kafa",
            "body_other": "Diğer vücut bölümü",
        },
    },
    "en": {
        "cal_title": "Calibration: predicted vs. observed completion",
        "cal_x": "Predicted completion probability", "cal_y": "Observed completion rate",
        "ideal": "Perfect calibration",
        "coef_title": "Effects on pass completion (logit, 90% HDI)", "coef_x": "Effect per SD (logit)",
        "ev_title": "Mean expected value (xT) by pass destination",
        "ev_cbar": "Mean expected value",
        "xt_title": "Expected threat (xT): value of having the ball in each zone", "xt_cbar": "xT",
        "pf_title": "Passer effect: completion above expectation (logit, 90% HDI)",
        "pf_x": "Player effect (logit)",
        "ff_title": "{player}: completion probability {p:.0f}%",
        "ff_team": "Teammate", "ff_opp": "Opponent", "ff_area": "Visible area",
        "models": {"logistic": "Logistic", "hgb": "Gradient boosting", "bayes": "Bayesian hierarchical"},
        "features": {
            "length": "Pass length", "length_sq": "Pass length²", "x": "Start x", "end_x": "End x",
            "end_y_abs": "End distance from the pitch's long axis", "nearest_opp_line": "Nearest opponent to pass line",
            "opp_in_lane": "Opponents in passing lane", "n_visible_opp": "Visible opponents",
            "n_visible_team": "Visible teammates", "visible_area": "Visible area",
            "under_pressure": "Under pressure", "height_low": "Low pass", "height_high": "High pass",
            "body_head": "Header", "body_other": "Other body part",
        },
    },
}


def _style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c3c2b7")
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(color=GRIDLINE, linewidth=0.6)
    ax.set_axisbelow(True)


def calibration_plot(tables: dict[str, pd.DataFrame], lang: str = "tr"):
    L = LABELS[lang]
    fig, ax = plt.subplots(figsize=(6, 5.5), facecolor=SURFACE)
    _style(ax)
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--", label=L["ideal"])
    for name, t in tables.items():
        c = MODEL_COLORS.get(name, BLUE)
        ax.plot(t.p_mean, t.y_mean, color=c, lw=2, marker="o", ms=6, mec=SURFACE, mew=1.5,
                label=L["models"].get(name, name))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_title(L["cal_title"], color=INK, loc="left", fontsize=11)
    ax.set_xlabel(L["cal_x"], color=INK2)
    ax.set_ylabel(L["cal_y"], color=INK2)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    return fig


def _forest(ax, labels, mean, lo, hi, color):
    y = np.arange(len(labels))[::-1]
    ax.hlines(y, lo, hi, color=color, lw=2)
    ax.plot(mean, y, "o", color=color, ms=7, mec=SURFACE, mew=1.5)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_yticks(y, labels)
    ax.grid(axis="y", visible=False)


def coef_forest(coef: pd.DataFrame, lang: str = "tr"):
    L = LABELS[lang]
    t = coef.sort_values("mean")
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(t) + 1.2), facecolor=SURFACE)
    _style(ax)
    labels = [L["features"].get(n, n) for n in t.name]
    _forest(ax, labels, t["mean"], t.hdi_low, t.hdi_high, BLUE)
    ax.set_title(L["coef_title"], color=INK, loc="left", fontsize=11)
    ax.set_xlabel(L["coef_x"], color=INK2)
    fig.tight_layout()
    return fig


def ev_map(df: pd.DataFrame, grid_shape=GRID, lang: str = "tr"):
    L = LABELS[lang]
    pitch = Pitch(pitch_type="statsbomb", line_color=MUTED, pitch_color=SURFACE, linewidth=1, line_zorder=2)
    fig, ax = pitch.draw(figsize=(8, 5.6))
    fig.set_facecolor(SURFACE)
    stat = pitch.bin_statistic(df.end_x, df.end_y, values=df.ev, statistic="mean", bins=grid_shape)
    v = np.nan_to_num(stat["statistic"])
    lim = max(abs(v.min()), abs(v.max()), 1e-6)
    mesh = pitch.heatmap(stat, ax=ax, cmap=DIVERGING, norm=TwoSlopeNorm(0, -lim, lim), edgecolors=SURFACE, lw=0.5)
    cb = fig.colorbar(mesh, ax=ax, shrink=0.7, pad=0.02)
    cb.set_label(L["ev_cbar"], color=INK2)
    ax.set_title(L["ev_title"], color=INK, loc="left", fontsize=11)
    return fig


def passer_forest(table: pd.DataFrame, top: int = 20, lang: str = "tr"):
    L = LABELS[lang]
    t = table.sort_values("mean", ascending=False).head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(t) + 1.3), facecolor=SURFACE)
    _style(ax)
    labels = [f"{p} ({tm})" for p, tm in zip(t.player, t.team)]
    _forest(ax, labels[::-1], t["mean"][::-1], t.hdi_low[::-1], t.hdi_high[::-1], BLUE)
    ax.set_title(L["pf_title"], color=INK, loc="left", fontsize=11)
    ax.set_xlabel(L["pf_x"], color=INK2)
    fig.tight_layout()
    return fig


def freeze_frame_plot(frame: dict, pass_row: pd.Series, p: float, lang: str = "tr"):
    L = LABELS[lang]
    pitch = Pitch(pitch_type="statsbomb", line_color=MUTED, pitch_color=SURFACE, linewidth=1, line_zorder=2)
    fig, ax = pitch.draw(figsize=(8, 5.6))
    fig.set_facecolor(SURFACE)
    area = np.asarray(frame.get("visible_area", []), float).reshape(-1, 2)
    if len(area):
        ax.fill(area[:, 0], area[:, 1], color=GRIDLINE, alpha=0.6, zorder=1, label=L["ff_area"])
    ff = frame.get("freeze_frame", [])
    team = np.array([q["location"] for q in ff if q.get("teammate")], float).reshape(-1, 2)
    opp = np.array([q["location"] for q in ff if not q.get("teammate")], float).reshape(-1, 2)
    pitch.scatter(team[:, 0], team[:, 1], ax=ax, s=90, color=BLUE, edgecolors=SURFACE, lw=1.5, zorder=3,
                  label=L["ff_team"])
    pitch.scatter(opp[:, 0], opp[:, 1], ax=ax, s=90, color=ORANGE, edgecolors=SURFACE, lw=1.5, zorder=3,
                  label=L["ff_opp"])
    pitch.arrows(pass_row.x, pass_row.y, pass_row.end_x, pass_row.end_y, ax=ax, color=INK, width=2,
                 headwidth=5, headlength=5, zorder=4)
    ax.set_title(L["ff_title"].format(player=pass_row.player, p=100 * p), color=INK, loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06))
    return fig


def xt_map(grid: np.ndarray, lang: str = "tr"):
    L = LABELS[lang]
    pitch = Pitch(pitch_type="statsbomb", line_color=MUTED, pitch_color=SURFACE, linewidth=1, line_zorder=2)
    fig, ax = pitch.draw(figsize=(8, 5.6))
    fig.set_facecolor(SURFACE)
    stat = pitch.bin_statistic([0], [0], statistic="count", bins=grid.shape)
    stat["statistic"] = grid.T  # mplsoccer: satırlar y, sütunlar x
    cmap = LinearSegmentedColormap.from_list("seq", ["#cde2fb", "#2a78d6", "#0d366b"])
    mesh = pitch.heatmap(stat, ax=ax, cmap=cmap, edgecolors=SURFACE, lw=0.5)
    cb = fig.colorbar(mesh, ax=ax, shrink=0.7, pad=0.02)
    cb.set_label(L["xt_cbar"], color=INK2)
    ax.set_title(L["xt_title"], color=INK, loc="left", fontsize=11)
    return fig


# --- Bölüm 2: pres ---
GREY = "#898781"
SERIES = [BLUE, ORANGE, AQUA, "#eda100"]
LABELS_PART2 = {
    "tr": {
        "km_title": "Top kaybından sonra geri kazanma (Kaplan–Meier)",
        "km_x": "Kayıptan sonra geçen süre (sn)", "km_y": "Topu geri kazanmış olma olasılığı",
        "all": "Tüm takımlar",
        "rm_title": "Kayıp yerine göre 5 saniyede geri kazanma oranı", "rm_cbar": "5 sn içinde geri kazanma",
        "rm_note": "Kaybeden takımın hücum yönü soldan sağa; 30'dan az kayıplı bölgeler boş.",
        "tf_title_press": "Pres etkisi: topu ne çabuk geri alıyor (logit, %90 HDI)",
        "tf_title_escape": "Kaçış etkisi: kazandığı topu ne kadar tutuyor (logit, %90 HDI)",
        "tf_x_press": "Geri kazanma tehlikesine etki (logit)",
        "tf_x_escape": "Rakibin geri kazanma tehlikesine etki (logit; düşük = iyi)",
        "hb_title": "Temel tehlike: saniye başına geri kazanma olasılığı",
        "hb_x": "Kayıptan sonraki saniye", "hb_y": "O saniyede geri kazanma olasılığı",
    },
    "en": {
        "km_title": "Regaining the ball after a loss (Kaplan–Meier)",
        "km_x": "Seconds since the loss", "km_y": "Probability the ball has been regained",
        "all": "All teams",
        "rm_title": "Share of losses regained within 5 seconds, by loss location", "rm_cbar": "Regained within 5 s",
        "rm_note": "Losing team attacks left to right; zones with fewer than 30 losses left blank.",
        "tf_title_press": "Press effect: how fast a team wins the ball back (logit, 90% HDI)",
        "tf_title_escape": "Escape effect: how well a team keeps the ball it just won (logit, 90% HDI)",
        "tf_x_press": "Effect on the regain hazard (logit)",
        "tf_x_escape": "Effect on the opponent's regain hazard (logit; lower = better)",
        "hb_title": "Baseline hazard: probability of a regain in each second",
        "hb_x": "Second after the loss", "hb_y": "Probability of regaining in that second",
    },
}
for _lang in LABELS:
    LABELS[_lang].update(LABELS_PART2[_lang])


def km_plot(curves: dict, lang: str = "tr"):
    L = LABELS[lang]
    fig, ax = plt.subplots(figsize=(7, 5), facecolor=SURFACE)
    _style(ax)
    k = 0
    for name, (t, cum) in curves.items():
        if name == "all":
            ax.step(t, cum, where="post", color=GREY, lw=1.5, ls="--", label=L["all"])
        else:
            ax.step(t, cum, where="post", color=SERIES[k % len(SERIES)], lw=2, label=name)
            k += 1
    ax.set(xlim=(0, 20), ylim=(0, None))
    ax.set_title(L["km_title"], color=INK, loc="left", fontsize=11)
    ax.set_xlabel(L["km_x"], color=INK2)
    ax.set_ylabel(L["km_y"], color=INK2)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    return fig


def regain_map(df: pd.DataFrame, lang: str = "tr", bins=(6, 4), min_n: int = 30):
    L = LABELS[lang]
    pitch = Pitch(pitch_type="statsbomb", line_color=MUTED, pitch_color=SURFACE, linewidth=1, line_zorder=2)
    fig, ax = pitch.draw(figsize=(8, 5.6))
    fig.set_facecolor(SURFACE)
    won = ((df["event"] == 1) & (df["T"] <= 5)).astype(float)
    stat = pitch.bin_statistic(df.x, df.y, values=won, statistic="mean", bins=bins)
    cnt = pitch.bin_statistic(df.x, df.y, statistic="count", bins=bins)["statistic"]
    stat["statistic"] = np.where(cnt >= min_n, stat["statistic"], np.nan)
    cmap = LinearSegmentedColormap.from_list("seq", ["#cde2fb", "#2a78d6", "#0d366b"])
    mesh = pitch.heatmap(stat, ax=ax, cmap=cmap, edgecolors=SURFACE, lw=0.5)
    cb = fig.colorbar(mesh, ax=ax, shrink=0.7, pad=0.02)
    cb.set_label(L["rm_cbar"], color=INK2)
    ax.set_title(L["rm_title"], color=INK, loc="left", fontsize=11)
    fig.text(0.02, 0.02, L["rm_note"], color=INK2, fontsize=8)
    return fig


def team_forest(table: pd.DataFrame, which: str, lang: str = "tr", highlight: str = "Turkey"):
    L = LABELS[lang]
    m, lo, hi = f"mean_{which}", f"hdi_low_{which}", f"hdi_high_{which}"
    t = table.sort_values(m, ascending=False).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7, 0.22 * len(t) + 1.3), facecolor=SURFACE)
    _style(ax)
    y = np.arange(len(t))[::-1]
    colors = [ORANGE if tm == highlight else BLUE for tm in t.team]
    ax.hlines(y, t[lo], t[hi], color=colors, lw=1.6)
    ax.scatter(t[m], y, color=colors, s=28, edgecolors=SURFACE, linewidths=1, zorder=3)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_yticks(y, t.team, fontsize=8)
    for lbl in ax.get_yticklabels():
        if lbl.get_text() == highlight:
            lbl.set_color(INK)
            lbl.set_fontweight("bold")
    ax.grid(axis="y", visible=False)
    ax.set_title(L[f"tf_title_{which}"], color=INK, loc="left", fontsize=11)
    ax.set_xlabel(L[f"tf_x_{which}"], color=INK2)
    fig.tight_layout()
    return fig


def hazard_baseline_plot(idata, lang: str = "tr"):
    L = LABELS[lang]
    g = idata["posterior"]["gamma"].values
    g = g.reshape((-1,) + g.shape[2:])
    h = 1.0 / (1.0 + np.exp(-g))
    sec = np.arange(1, h.shape[1] + 1)
    fig, ax = plt.subplots(figsize=(7, 4.5), facecolor=SURFACE)
    _style(ax)
    ax.fill_between(sec, np.quantile(h, 0.05, axis=0), np.quantile(h, 0.95, axis=0), color=BLUE, alpha=0.2, lw=0)
    ax.plot(sec, h.mean(0), color=BLUE, lw=2, marker="o", ms=5, mec=SURFACE, mew=1)
    ax.set(xlim=(0.5, sec[-1] + 0.5), ylim=(0, None))
    ax.set_title(L["hb_title"], color=INK, loc="left", fontsize=11)
    ax.set_xlabel(L["hb_x"], color=INK2)
    ax.set_ylabel(L["hb_y"], color=INK2)
    fig.tight_layout()
    return fig


RED = "#e34948"
LABELS_PART3 = {
    "tr": {
        "pcm_title": "Alan kontrolü: topu önce kim alır? ({mode})", "pcm_vel": "hızlarla", "pcm_novel": "hızsız",
        "pcm_cbar": "Topa sahip takımın kontrol olasılığı", "pcm_team": "Topa sahip takım", "pcm_opp": "Rakip",
        "pcc_title_ll": "Pas başarısını açıklama\n(maç dışı log-kayıp; düşük = iyi)",
        "pcc_title_diff": "Kaybedilen bilgi\n(log-kayıp artışı, %95 aralık)", "pcc_x_ll": "Log-kayıp",
        "pcc_x_diff": "Log-kayıp artışı",
        "pcc_models": {"const": "Sabit oran", "pc_vel": "Hızlı", "pc_novel": "Hızsız", "pc_window": "Hızsız + 360 penceresi"},
        "pcc_diffs": {"novel-vel": "Hızı bilmemek", "window-novel": "Pencere (hızsıza ek)",
                      "window-vel": "İkisi birden"},
        "pe_title": "Top kaybından sonra 2 saniye: kaybeden takımın kontrolü",
        "pe_t0": "Kayıp anı", "pe_t1": "2 sn sonra", "pe_cbar": "Kaybeden takımın kontrol olasılığı",
        "pe_loser": "Topu kaybeden", "pe_winner": "Topu kazanan",
    },
    "en": {
        "pcm_title": "Pitch control: who gets to the ball first? ({mode})", "pcm_vel": "with velocities",
        "pcm_novel": "without velocities",
        "pcm_cbar": "Control probability of the team in possession", "pcm_team": "Team in possession",
        "pcm_opp": "Opponent",
        "pcc_title_ll": "Explaining pass completion\n(out-of-match log-loss; lower = better)",
        "pcc_title_diff": "Information lost\n(increase in log-loss, 95% interval)", "pcc_x_ll": "Log-loss",
        "pcc_x_diff": "Increase in log-loss",
        "pcc_models": {"const": "Constant rate", "pc_vel": "With velocities", "pc_novel": "No velocities",
                       "pc_window": "No velocities + 360 window"},
        "pcc_diffs": {"novel-vel": "Not knowing velocity", "window-novel": "Window (on top of no velocity)",
                      "window-vel": "Both together"},
        "pe_title": "Two seconds after a loss: the losing team's control",
        "pe_t0": "Moment of the loss", "pe_t1": "2 s later", "pe_cbar": "Losing team's control probability",
        "pe_loser": "Team that lost the ball", "pe_winner": "Team that won it",
    },
}
for _lang in LABELS:
    LABELS[_lang].update(LABELS_PART3[_lang])
LABELS["tr"]["features"]["pc_end"] = "Bitiş noktasında alan kontrolü"
LABELS["en"]["features"]["pc_end"] = "Pitch control at the end point"


def _pc_panel(ax, tr, frame, team, keepers, velocities, pitch):
    from src.futbol.pc_press import scene, scene_control
    from src.futbol.pitch_control import pitch_grid

    sc = scene(tr, frame, team, keepers)
    nx, ny = 50, 32
    z = scene_control(sc, pitch_grid(nx, ny), velocities).reshape(ny, nx)
    xs, ys = np.linspace(0, 105, nx + 1), np.linspace(0, 68, ny + 1)
    mesh = ax.pcolormesh(xs, ys, z, cmap=DIVERGING, vmin=0, vmax=1, alpha=0.75, zorder=1)
    pitch.draw(ax=ax)
    for xy, v, col in ((sc["att_xy"], sc["att_v"], BLUE), (sc["def_xy"], sc["def_v"], RED)):
        ax.scatter(xy[:, 0], xy[:, 1], s=60, color=col, edgecolors=SURFACE, linewidths=1.5, zorder=4)
        if velocities:
            ax.quiver(xy[:, 0], xy[:, 1], v[:, 0], v[:, 1], color=col, angles="xy", scale_units="xy", scale=1,
                      width=0.003, zorder=3)
    if np.isfinite(sc["ball"]).all():
        ax.scatter(*sc["ball"], s=30, color=INK, edgecolors=SURFACE, linewidths=1, zorder=5)
    return mesh


def _custom_pitch():
    return Pitch(pitch_type="custom", pitch_length=105, pitch_width=68, line_color=INK2, linewidth=1,
                 line_zorder=2, pitch_color=SURFACE)


def pitch_control_map(tr: pd.DataFrame, frame: int, keepers: dict, team: str, lang: str = "tr",
                      velocities: bool = True):
    L = LABELS[lang]
    fig, ax = plt.subplots(figsize=(8, 5.6), facecolor=SURFACE)
    mesh = _pc_panel(ax, tr, frame, team, keepers, velocities, _custom_pitch())
    ax.set_title(L["pcm_title"].format(mode=L["pcm_vel"] if velocities else L["pcm_novel"]), color=INK, loc="left",
                 fontsize=11)
    cb = fig.colorbar(mesh, ax=ax, orientation="horizontal", fraction=0.05, pad=0.1)
    cb.set_label(L["pcm_cbar"], color=INK2)
    ax.scatter([], [], color=BLUE, s=40, label=L["pcm_team"])
    ax.scatter([], [], color=RED, s=40, label=L["pcm_opp"])
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2)
    fig.tight_layout()
    return fig


def pc_comparison_plot(table: pd.DataFrame, lang: str = "tr"):
    L = LABELS[lang]
    t = table.set_index("model")
    models = ["const", "pc_vel", "pc_novel", "pc_window"]
    diffs = ["novel-vel", "window-novel", "window-vel"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.6), facecolor=SURFACE, gridspec_kw={"width_ratios": [1, 1]})
    for ax in (a1, a2):
        _style(ax)
        ax.grid(axis="y", visible=False)
    y = np.arange(len(models))[::-1]
    a1.barh(y, t.loc[models, "log_loss"], color=[MUTED, BLUE, BLUE, BLUE], height=0.6)
    for yy, v in zip(y, t.loc[models, "log_loss"]):
        a1.text(v + 0.005, yy, f"{v:.3f}", va="center", fontsize=9, color=INK2)
    a1.set_yticks(y, [L["pcc_models"][m] for m in models])
    a1.set_title(L["pcc_title_ll"], color=INK, loc="left", fontsize=10)
    a1.set_xlabel(L["pcc_x_ll"], color=INK2)
    _forest(a2, [L["pcc_diffs"][d] for d in diffs], t.loc[diffs, "diff"], t.loc[diffs, "lo"], t.loc[diffs, "hi"],
            ORANGE)
    a2.set_title(L["pcc_title_diff"], color=INK, loc="left", fontsize=10)
    a2.set_xlabel(L["pcc_x_diff"], color=INK2)
    fig.tight_layout()
    return fig


def press_example_plot(tr: pd.DataFrame, loss_row, keepers: dict, lang: str = "tr", seconds: float = 2.0):
    L = LABELS[lang]
    t0 = int(loss_row["t0_frame"])
    t1 = t0 + int(round(seconds * 25))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), facecolor=SURFACE)
    pitch = _custom_pitch()
    mesh = None
    for ax, fr, key in zip(axes, (t0, t1), ("pe_t0", "pe_t1")):
        mesh = _pc_panel(ax, tr, fr, loss_row["loser"], keepers, True, pitch)
        ax.set_title(L[key], color=INK2, loc="left", fontsize=10)
    fig.suptitle(L["pe_title"], color=INK, x=0.01, ha="left", fontsize=11)
    axes[1].scatter([], [], color=BLUE, s=40, label=L["pe_loser"])
    axes[1].scatter([], [], color=RED, s=40, label=L["pe_winner"])
    axes[1].legend(frameon=False, fontsize=9, loc="lower right", bbox_to_anchor=(1, 1.0), ncol=2)
    cb = fig.colorbar(mesh, ax=axes, orientation="horizontal", fraction=0.05, pad=0.05)
    cb.set_label(L["pe_cbar"], color=INK2)
    return fig


LABELS_PART4 = {
    "tr": {
        "cvh_title": "Konum hatası (eşleşen oyuncular, test)", "cvh_x": "Hata (m)", "cvh_y": "Pay",
        "scen": {"A": "A: kusursuz kalibrasyon", "B": "B: tam hat", "C": "C: GT kutular, bizim kalibrasyon",
                 "A_coco": "A, hazır COCO modeli", "B_coco": "B, hazır COCO modeli"},
        "cvd_err": "Medyan konum hatası (m)", "cvd_miss": "Kaçırılan oyuncu payı",
        "cvd_x": "Kameraya yakın kenar çizgisinden uzaklık",
        "bins": ["0–20 m", "20–40 m", "40+ m"],
        "cvb_err": "Medyan konum hatası (m, %95 aralık)", "cvb_miss": "Kaçırılan oyuncu payı (%95 aralık)",
        "cvb_title": "Hata bütçesi: kalibrasyon mu, tespit mi?",
        "nf_clean": "Temiz 360 çerçevesi", "nf_noisy": "Hat hatasıyla bozulmuş kopya",
        "nf_team": "Pası atanın takımı", "nf_opp": "Rakip", "nf_actor": "Pası atan",
        "pp_dp": "Ortalama |ΔP| (test)", "pp_ll": "Log-kayıp artışı (test)", "pp_rank": "Sıralama uyumu",
        "pp_title": "Hat hatası pas modeline ne kadar yansıyor? (8 kopya, en küçük–en büyük)",
        "pp_models": {"hgb": "Gradyan artırma", "logistic": "Lojistik"},
        "pp_rank_meas": {"rank_spearman": "Spearman", "rank_top20_overlap": "İlk 20 örtüşmesi"},
    },
    "en": {
        "cvh_title": "Position error (matched players, test)", "cvh_x": "Error (m)", "cvh_y": "Share",
        "scen": {"A": "A: perfect calibration", "B": "B: full pipeline", "C": "C: GT boxes, our calibration",
                 "A_coco": "A, off-the-shelf COCO model", "B_coco": "B, off-the-shelf COCO model"},
        "cvd_err": "Median position error (m)", "cvd_miss": "Share of players missed",
        "cvd_x": "Distance from the touchline nearest the camera",
        "bins": ["0–20 m", "20–40 m", "40+ m"],
        "cvb_err": "Median position error (m, 95% interval)", "cvb_miss": "Share of players missed (95% interval)",
        "cvb_title": "Error budget: calibration or detection?",
        "nf_clean": "Clean 360 frame", "nf_noisy": "Copy corrupted with pipeline error",
        "nf_team": "Passer's team", "nf_opp": "Opponent", "nf_actor": "Passer",
        "pp_dp": "Mean |ΔP| (test)", "pp_ll": "Increase in log-loss (test)", "pp_rank": "Ranking agreement",
        "pp_title": "How much does pipeline error reach the pass model? (8 copies, min–max)",
        "pp_models": {"hgb": "Gradient boosting", "logistic": "Logistic"},
        "pp_rank_meas": {"rank_spearman": "Spearman", "rank_top20_overlap": "Top-20 overlap"},
    },
}
for _lang in LABELS:
    LABELS[_lang].update(LABELS_PART4[_lang])
SCEN_COLOR = {"A": BLUE, "B": ORANGE, "C": AQUA, "A_coco": MUTED, "B_coco": INK2}


def cv_error_hist(err: pd.DataFrame, lang: str = "tr"):
    L = LABELS[lang]
    fig, ax = plt.subplots(figsize=(7, 3.8), facecolor=SURFACE)
    _style(ax)
    bins = np.linspace(0, 6, 49)
    for sc in ("A", "B"):
        m = err[(err.scenario == sc) & err.matched]
        e = np.clip(np.hypot(m.e_along, m.e_depth), 0, 6)
        ax.hist(e, bins=bins, histtype="step", lw=2, color=SCEN_COLOR[sc], weights=np.full(len(e), 1 / max(len(e), 1)),
                label=f"{L['scen'][sc]} (medyan {np.median(e):.2f} m)" if lang == "tr"
                else f"{L['scen'][sc]} (median {np.median(e):.2f} m)")
    ax.set_title(L["cvh_title"], color=INK, loc="left", fontsize=10)
    ax.set_xlabel(L["cvh_x"], color=INK2)
    ax.set_ylabel(L["cvh_y"], color=INK2)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    return fig


def cv_error_by_depth(table: pd.DataFrame, lang: str = "tr"):
    L = LABELS[lang]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), facecolor=SURFACE)
    scen = [s for s in ("A", "B", "C") if s in set(table.scenario)]
    for ax, met, key in zip(axes, ("median_error_m", "miss_rate"), ("cvd_err", "cvd_miss")):
        _style(ax)
        for k, sc in enumerate(scen):
            t = table[(table.scenario == sc) & (table.metric == met)].sort_values("depth_bin")
            x = t.depth_bin.to_numpy() + (k - (len(scen) - 1) / 2) * 0.12
            ax.errorbar(x, t.value, yerr=[t.value - t.lo, t.hi - t.value], fmt="o-", color=SCEN_COLOR[sc], lw=1.5,
                        ms=6, capsize=0, label=L["scen"][sc])
        ax.set_xticks(range(3), L["bins"])
        ax.set_title(L[key], color=INK, loc="left", fontsize=10)
        ax.set_xlabel(L["cvd_x"], color=INK2)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def cv_budget(summary: pd.DataFrame, lang: str = "tr"):
    L = LABELS[lang]
    scen = [s for s in ("A", "B", "C", "A_coco", "B_coco") if s in set(summary.scenario)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), facecolor=SURFACE)
    for ax, met, key in zip(axes, ("median_error_m", "miss_rate"), ("cvb_err", "cvb_miss")):
        _style(ax)
        t = summary[summary.metric == met].set_index("scenario").loc[scen]
        y = np.arange(len(scen))[::-1]
        ax.barh(y, t.value, color=[SCEN_COLOR[s] for s in scen], height=0.6)
        ax.hlines(y, t.lo, t.hi, color=INK, lw=1.2)
        ax.set_yticks(y, [L["scen"][s] for s in scen])
        ax.grid(axis="y", visible=False)
        ax.set_xlabel(L[key], color=INK2)
    axes[0].set_title(L["cvb_title"], color=INK, loc="left", fontsize=10)
    fig.tight_layout()
    return fig


def noisy_frame_example(frame: dict, noisy: dict, lang: str = "tr"):
    L = LABELS[lang]
    pitch = Pitch(pitch_type="statsbomb", line_color=MUTED, pitch_color=SURFACE, linewidth=1, line_zorder=2)
    fig, axes = pitch.draw(nrows=1, ncols=2, figsize=(12, 4.6))
    fig.set_facecolor(SURFACE)
    for ax, f, key in zip(axes, (frame, noisy), ("nf_clean", "nf_noisy")):
        area = np.asarray(f.get("visible_area", []), float).reshape(-1, 2)
        if len(area):
            ax.fill(area[:, 0], area[:, 1], color=GRIDLINE, alpha=0.6, zorder=1)
        ff = f.get("freeze_frame", [])
        for sel, color, lab in ((lambda q: q.get("actor"), INK, "nf_actor"),
                                (lambda q: q.get("teammate") and not q.get("actor"), BLUE, "nf_team"),
                                (lambda q: not q.get("teammate"), RED, "nf_opp")):
            xy = np.array([q["location"] for q in ff if sel(q)], float).reshape(-1, 2)
            pitch.scatter(xy[:, 0], xy[:, 1], ax=ax, s=80, color=color, edgecolors=SURFACE, lw=1.5, zorder=3,
                          label=L[lab])
        ax.set_title(L[key], color=INK, loc="left", fontsize=10)
    axes[1].legend(frameon=False, fontsize=9, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.08))
    return fig


def propagation_plot(table: pd.DataFrame, lang: str = "tr"):
    L = LABELS[lang]
    t = table.set_index(["scenario", "measure"])
    scen = [s for s in ("A", "B") if s in set(table.scenario)]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), facecolor=SURFACE)
    panels = [("pp_dp", [f"{m}_mean_abs_dp" for m in ("hgb", "logistic")], L["pp_models"]),
              ("pp_ll", [f"{m}_logloss_change" for m in ("hgb", "logistic")], L["pp_models"]),
              ("pp_rank", ["rank_spearman", "rank_top20_overlap"], L["pp_rank_meas"])]
    for ax, (key, measures, names) in zip(axes, panels):
        _style(ax)
        ax.grid(axis="y", visible=False)
        for k, sc in enumerate(scen):
            y = np.arange(len(measures))[::-1] + (0.18 if k == 0 else -0.18)
            r = t.loc[[(sc, m) for m in measures]]
            ax.barh(y, r["mean"], height=0.32, color=SCEN_COLOR[sc], label=L["scen"][sc])
            ax.hlines(y, r["min"], r["max"], color=INK, lw=1.2)
        lab = [names[m.split("_")[0]] if key != "pp_rank" else names[m] for m in measures]
        ax.set_yticks(np.arange(len(measures))[::-1], lab)
        ax.set_xlabel(L[key], color=INK2)
    axes[0].set_title(L["pp_title"], color=INK, loc="left", fontsize=10)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=8, loc="upper right", ncol=len(scen))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig
