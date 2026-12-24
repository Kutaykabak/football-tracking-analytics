"""Web sitesi için veri: `site/data.js` (dilden bağımsız; metinler sayfalarda).

Yayın karelerinden hiçbir şey yok: yalnız tablolar, bir StatsBomb 360 çerçevesi (açık veri) ve ölçülen konum
hatalarının (sayılar) bir alt örneği.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.futbol.geometry import SB_TO_M
from src.futbol.noise import BINS, NoiseModel, near_side_360

SITE = Path("site")
TABLES = Path("reports/tables")


def _m(xy) -> list[float]:
    return [round(float(xy[0]) * SB_TO_M[0], 3), round(float(xy[1]) * SB_TO_M[1], 3)]


def site_frame(frame: dict, start, end, rng=None) -> dict:
    """360 çerçevesi metre cinsinden: oyuncular (hücum = pası atanın takımı), top, pasın bitişi, görünür alan,
    kameraya yakın kenar (−1: y = 0, +1: y = 68)."""
    rng = np.random.default_rng(0) if rng is None else rng
    players = []
    for p in frame.get("freeze_frame", []):
        x, y = _m(p["location"])
        players.append({"x": x, "y": y, "att": bool(p.get("teammate")), "gk": bool(p.get("keeper")),
                        "actor": bool(p.get("actor"))})
    va = np.asarray(frame.get("visible_area") or [], float).reshape(-1, 2)
    near, _ = near_side_360(frame.get("visible_area"), rng)
    return {"players": players, "ball": _m(start), "end": _m(end), "visible": [_m(q) for q in va], "near": int(near)}


def noise_pool(model: NoiseModel, n_frames: int, rng) -> dict:
    """Ölçülen kalibreli karelerden alt örnek: her kare ortak kayması ve kendi sapmaları (boyuna, derinlik, dilim)."""
    k_all = len(model.shared_pool)
    ks = rng.choice(k_all, size=min(n_frames, k_all), replace=False)
    frames = []
    for k in np.sort(ks):
        idx = np.flatnonzero(model.dev_frame == k)
        devs = [[round(float(model.dev_pool[i, 0]), 3), round(float(model.dev_pool[i, 1]), 3), int(model.dev_bin[i])]
                for i in idx]
        frames.append({"shared": [round(float(v), 3) for v in model.shared_pool[k]], "devs": devs})
    return {"frames": frames, "bias": [round(float(b), 3) for b in model.depth_bias],
            "p_miss": [round(float(p), 4) for p in model.p_miss], "p_flip": round(float(model.p_flip), 4),
            "bins": [float(b) for b in BINS]}


TR_LETTERS = {"Samet Akaydin": "Samet Akaydın", "Ferdi Kadioglu": "Ferdi Kadıoğlu"}  # StatsBomb takma adı harfsiz


def nicknames(lineups) -> dict:
    """StatsBomb kadro dosyalarından resmi ad → bilinen ad (takma ad yoksa resmi ad)."""
    out = {}
    for match in lineups:
        for team in match or []:
            for p in team.get("lineup", []):
                out[p["player_name"]] = p.get("player_nickname") or p["player_name"]
    return {k: TR_LETTERS.get(v, v) for k, v in out.items()}


def _lineups(match_ids) -> list:
    from src.futbol.statsbomb import fetch_json

    return [fetch_json(f"lineups/{int(m)}.json") for m in match_ids]


def _hero(passes: pd.DataFrame, names: dict) -> dict:
    """Türkiye'nin Euro 2024'teki, en çok oyuncunun göründüğü başarılı ileri paslarından biri."""
    from src.futbol.statsbomb import load_events, load_frames

    c = passes[(passes.team == "Turkey") & (passes.match_id >= 3930000) & passes.success
               & (passes.end_x - passes.x > 12) & (passes.x > 40)].copy()
    c["n_vis"] = c.n_visible_opp + c.n_visible_team
    row = c.sort_values(["n_vis", "visible_area"], ascending=False).iloc[0]
    fr = next(f for f in load_frames(int(row.match_id)) if f["event_uuid"] == row.event_id)
    ev = load_events(int(row.match_id))
    e = next(x for x in ev if x["id"] == row.event_id)
    teams = sorted({x["team"]["name"] for x in ev if "team" in x})
    out = site_frame(fr, (row.x, row.y), (row.end_x, row.end_y))
    out.update({"opponent": next(t for t in teams if t != "Turkey"), "minute": int(e["minute"]),
                "passer": names.get(row.player, row.player)})
    return out


def _quantiles(model: NoiseModel, scenario: str) -> dict:
    from src.futbol.noise import sample_errors

    e = pd.read_parquet(f"data/processed/cv_errors_{scenario}.parquet")
    ok = pd.read_parquet(f"data/processed/cv_frames_{scenario}.parquet").query("calib_ok")[["clip", "frame"]]
    e = e.merge(ok, on=["clip", "frame"]).query("matched")
    rng = np.random.default_rng(0)
    sim = np.concatenate([sample_errors(model, g.depth_bin.to_numpy(), rng) for _, g in e.groupby(["clip", "frame"])])
    qs = (0.25, 0.5, 0.75, 0.9, 0.99)
    return {"q": list(qs), "measured": [round(float(np.quantile(np.hypot(e.e_along, e.e_depth), q)), 3) for q in qs],
            "model": [round(float(np.quantile(np.hypot(sim[:, 0], sim[:, 1]), q)), 3) for q in qs]}


def build(out: Path = SITE / "data.js") -> Path:
    passes = pd.read_parquet("data/processed/passes.parquet")
    models = {s: NoiseModel.from_json(json.load(open(f"models/noise_{s}.json"))) for s in ("A", "B")}
    rng = np.random.default_rng(2026)
    tm = pd.read_csv("models/test_metrics.csv")
    passers = pd.read_csv(TABLES / "passers.csv")
    press = pd.read_csv(TABLES / "press_teams.csv")
    pc = pd.read_csv(TABLES / "pc_comparison.csv")
    summ = pd.read_csv(TABLES / "cv_summary.csv")
    prop = pd.read_csv(TABLES / "cv_propagation.csv")
    r = lambda v, d=3: None if pd.isna(v) else round(float(v), d)  # noqa: E731
    names = nicknames(_lineups(passes.match_id.unique()))
    data = {
        "hero": _hero(passes, names),
        "noise": {s: noise_pool(m, 600, rng) for s, m in models.items()},
        "part1": {
            "models": {row.model: {"log_loss": r(row.log_loss), "auc": r(row.auc)} for row in tm.itertuples()
                       if row.model in ("null", "logistic", "bayes", "hgb")},
            "passers": [{"player": names.get(p.player, p.player), "full": p.player, "team": p.team, "n": int(p.n), "mean": r(p.mean), "lo": r(p.hdi_low),
                         "hi": r(p.hdi_high)} for p in passers.itertuples()],
        },
        "part2": [{"team": t.team, "press": [r(t.mean_press), r(t.hdi_low_press), r(t.hdi_high_press)],
                   "escape": [r(t.mean_escape), r(t.hdi_low_escape), r(t.hdi_high_escape)], "n": int(t.n_losses)}
                  for t in press.itertuples()],
        "part3": {row.model: {"log_loss": r(row.log_loss), "auc": r(row.auc), "diff": r(row.diff),
                              "lo": r(row.lo), "hi": r(row.hi)} for row in pc.itertuples()},
        "part4": {
            "summary": {f"{s.scenario}|{s.metric}": [r(s.value), r(s.lo), r(s.hi)] for s in summ.itertuples()},
            "propagation": {f"{p.scenario}|{p.measure}": [r(p["mean"], 4), r(p["min"], 4), r(p["max"], 4)]
                            for _, p in prop.iterrows()},
            "bayes": json.load(open(TABLES / "cv_bayes_noisy.json")),
            "quantiles": {s: _quantiles(m, s) for s, m in models.items()},
        },
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("window.SITE_DATA = " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n",
                   encoding="utf-8")
    print(f"{out}: {out.stat().st_size / 1024:.0f} KB", flush=True)
    return out
