"""Web sitesi için veri: `site/data.js` (dilden bağımsız; metinler sayfalarda).

Yayın karelerinden hiçbir şey yok: yalnız tablolar, bir StatsBomb 360 çerçevesi (açık veri) ve ölçülen konum
hatalarının (sayılar) bir alt örneği.
"""
from __future__ import annotations

import base64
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


def _hero(names: dict, match_id: int = 3938639, scorer: str = "Arda") -> dict:
    """Türkiye–Gürcistan (Euro 2024) maçında Arda Güler'in golü: golden önceki pasın 360 çerçevesi, pas, top sürme ve
    şut (olay verisinden)."""
    from src.futbol.statsbomb import load_events, load_frames

    ev = load_events(match_id)
    shot = next(e for e in ev if e["type"]["name"] == "Shot" and e["shot"]["outcome"]["name"] == "Goal"
                and scorer in e["player"]["name"])
    kp = next(e for e in ev if e["id"] == shot["shot"]["key_pass_id"])
    fr = next(f for f in load_frames(match_id) if f["event_uuid"] == kp["id"])
    teams = sorted({x["team"]["name"] for x in ev if "team" in x})
    out = site_frame(fr, kp["location"], kp["pass"]["end_location"])
    out.update({"opponent": next(t for t in teams if t != "Turkey"),
                "passer": names.get(kp["player"]["name"], kp["player"]["name"]),
                "scorer": names.get(shot["player"]["name"], shot["player"]["name"]),
                "pass_time": f"{kp['minute']}:{kp['second']:02d}", "shot_time": f"{shot['minute']}:{shot['second']:02d}",
                "shot": [_m(shot["location"]), _m(shot["shot"]["end_location"][:2])]})
    return out


def encode_grid(values) -> str:
    """0–1 olasılıkları 0–255 baytlarına yuvarlayıp base64 (sayfada Uint8Array olarak çözülür)."""
    v = np.clip(np.round(np.asarray(values, float).ravel() * 255), 0, 255).astype(np.uint8)
    return base64.b64encode(v.tobytes()).decode("ascii")


def metrica_clip(tr: pd.DataFrame, shot_frame: int, team: str, keepers: dict, direction: int, before_s: float = 12.0,
                 after_s: float = 1.0, step: int = 5, nx: int = 35, ny: int = 23) -> dict:
    """Bir atağın kareleri (saniyede 25/step): oyuncular [x, y, hücum mu, kaleci mi], top ve her karede alan kontrolü
    (hızlı ve hızsız, hücum eden takım için). Hücum hep soldan sağa olacak şekilde gerekirse saha 180° döndürülür."""
    from src.futbol.kinematics import player_ids
    from src.futbol.pitch_control import pitch_control, pitch_grid

    fps = 25
    opp = "A" if team == "H" else "H"
    flip = direction == -1
    fx = (lambda x, y: (105.0 - x, 68.0 - y)) if flip else (lambda x, y: (x, y))
    sgn = -1.0 if flip else 1.0
    targets = pitch_grid(nx, ny)
    frames, pv, pn = [], [], []
    wanted = range(shot_frame - int(round(before_s * fps)), shot_frame + int(round(after_s * fps)) + 1, step)
    for f in [f for f in wanted if f in tr.index]:
        s = tr.loc[f]
        players = []
        xy_v = {True: [[], []], False: [[], []]}
        gk = {True: None, False: None}
        for side, att in ((team, True), (opp, False)):
            for pid in player_ids(tr, side):
                x, y = s[pid + "_x"], s[pid + "_y"]
                if not (np.isfinite(x) and np.isfinite(y)):
                    continue
                x, y = fx(x, y)
                vx, vy = (np.nan_to_num(s.get(pid + "_vx", 0.0)) * sgn, np.nan_to_num(s.get(pid + "_vy", 0.0)) * sgn)
                is_gk = keepers.get(side) == pid
                if is_gk:
                    gk[att] = len(xy_v[att][0])
                xy_v[att][0].append([x, y])
                xy_v[att][1].append([vx, vy])
                players.append([round(float(x), 2), round(float(y), 2), int(att), int(is_gk)])
        bx, by = s["ball_x"], s["ball_y"]
        ball = list(fx(bx, by)) if np.isfinite(bx) and np.isfinite(by) else None
        frames.append({"t": round((f - shot_frame) / fps, 2), "p": players,
                       "ball": None if ball is None else [round(float(ball[0]), 2), round(float(ball[1]), 2)]})
        a_xy, a_v = np.array(xy_v[True][0], float).reshape(-1, 2), np.array(xy_v[True][1], float).reshape(-1, 2)
        d_xy, d_v = np.array(xy_v[False][0], float).reshape(-1, 2), np.array(xy_v[False][1], float).reshape(-1, 2)
        b = np.array(ball if ball is not None else a_xy.mean(0), float)
        pv.append(pitch_control(a_xy, d_xy, b, targets, att_v=a_v, def_v=d_v, att_gk=gk[True], def_gk=gk[False]))
        pn.append(pitch_control(a_xy, d_xy, b, targets, att_gk=gk[True], def_gk=gk[False]))
    return {"fps": fps / step, "grid": [nx, ny], "frames": frames,
            "pc_vel": encode_grid(np.concatenate(pv)), "pc_novel": encode_grid(np.concatenate(pn))}


def _metrica(game: int = 1, shot_frame: int = 90005) -> dict:
    from src.futbol.kinematics import add_velocities, attack_direction, goalkeepers
    from src.futbol.metrica import load_game

    tr, ev = load_game(game)
    shot = ev[(ev.type == "SHOT") & (ev.start_frame == shot_frame)].iloc[0]
    tr = add_velocities(tr)
    clip = metrica_clip(tr, shot_frame, shot.team, goalkeepers(tr), attack_direction(tr, shot.team, int(shot.period)))
    w = ev[(ev.start_frame >= shot_frame - 300) & (ev.start_frame <= shot_frame)]
    clip["events"] = [{"t": round((r.start_frame - shot_frame) / 25, 2), "type": r.type, "subtype": r.subtype,
                       "att": int(r.team == shot.team)} for r in w.itertuples()]
    clip["game"], clip["minute"] = game, int(tr.loc[shot_frame, "time"] // 60)
    return clip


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
        "hero": _hero(names),
        "noise": {s: noise_pool(m, 300, rng) for s, m in models.items()},
        "part1": {
            "models": {row.model: {"log_loss": r(row.log_loss), "auc": r(row.auc)} for row in tm.itertuples()
                       if row.model in ("null", "logistic", "bayes", "hgb")},
            "passers": [{"player": names.get(p.player, p.player), "full": p.player, "team": p.team, "n": int(p.n), "mean": r(p.mean), "lo": r(p.hdi_low),
                         "hi": r(p.hdi_high)} for p in passers.itertuples()],
        },
        "part2": [{"team": t.team, "press": [r(t.mean_press), r(t.hdi_low_press), r(t.hdi_high_press)],
                   "escape": [r(t.mean_escape), r(t.hdi_low_escape), r(t.hdi_high_escape)], "n": int(t.n_losses)}
                  for t in press.itertuples()],
        "metrica": _metrica(),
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
