"""Pahalı adımlar: py -m src.futbol.run <adım>"""
from __future__ import annotations

import sys


def step_download() -> None:
    from src.futbol.statsbomb import load_events, load_frames, match_ids

    ids = match_ids()
    missing = 0
    for i, mid in enumerate(ids, 1):
        load_events(mid)
        if load_frames(mid) is None:
            missing += 1
        if i % 20 == 0:
            print(f"{i}/{len(ids)}", flush=True)
    print(f"{len(ids)} maç, {missing} tanesinde 360 yok")


def step_passes() -> None:
    from pathlib import Path

    from src.futbol.passes import build_pass_table
    from src.futbol.statsbomb import match_ids

    df = build_pass_table(match_ids())
    out = Path("data/processed/passes.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"{len(df)} pas, {df.match_id.nunique()} maç, başarı oranı {df.success.mean():.3f}, "
          f"actor_gap medyanı {df.actor_gap.median():.2f}, actor yok {df.actor_gap.isna().mean():.3%}")


def step_xt() -> None:
    from pathlib import Path

    import numpy as np
    import pandas as pd

    from src.futbol.statsbomb import load_events, match_ids
    from src.futbol.xt import fit_xt, moves_and_shots

    ms, ss = [], []
    for mid in match_ids():
        m, s = moves_and_shots(load_events(mid))
        ms.append(m)
        ss.append(s)
    moves, shots = pd.concat(ms, ignore_index=True), pd.concat(ss, ignore_index=True)
    grid = fit_xt(moves, shots)
    Path("models").mkdir(exist_ok=True)
    np.save("models/xt_grid.npy", grid)
    print(f"{len(moves)} hamle, {len(shots)} şut ({shots.goal.sum()} gol)")
    print(np.round(grid.T[::-1], 3))


def step_baselines() -> None:
    import pandas as pd

    from src.futbol.evaluate import _predict_all, cv_scores, metrics, split_by_match

    df = pd.read_parquet("data/processed/passes.parquet")
    tr, te = split_by_match(df)
    train, test = df.iloc[tr], df.iloc[te]
    cv = cv_scores(train, n_splits=5)
    cv.to_csv("models/cv_scores.csv", index=False)
    print(cv.groupby("model")[["log_loss", "brier", "auc"]].agg(["mean", "std"]).round(4))
    preds = _predict_all(train, test)
    out = pd.DataFrame({"event_id": test["event_id"].to_numpy(), "match_id": test["match_id"].to_numpy(),
                        "y": test["success"].to_numpy(), **{f"p_{k}": v for k, v in preds.items()}})
    out.to_parquet("models/baseline_test_preds.parquet", index=False)
    for k, v in preds.items():
        print("test", k, {a: round(b, 4) for a, b in metrics(out.y, v).items()})
    print(f"eğitim {len(train)} pas / {train.match_id.nunique()} maç, test {len(test)} / {test.match_id.nunique()}")

    from src.futbol.evaluate import paired_bootstrap

    nopc = _predict_all(train, test, drop=("pc_end",))
    rows = []
    for k in ("logistic", "hgb"):
        b = paired_bootstrap(out.y, preds[k], nopc[k], out.match_id)
        rows.append({"model": k, "log_loss_pc": metrics(out.y, preds[k])["log_loss"],
                     "log_loss_nopc": metrics(out.y, nopc[k])["log_loss"], **b})
    pc = pd.DataFrame(rows)
    pc.to_csv("models/baselines_pc.csv", index=False)
    print("pc'li - pc'siz (test log-kayip):")
    print(pc.round(4).to_string())


def _bayes_inputs(df, tr):
    from src.futbol.bayes_pass import index_groups
    from src.futbol.features import Standardizer, design_matrix

    train = df.iloc[tr]
    X = design_matrix(df)
    std = Standardizer().fit(X.iloc[tr])
    Z = std.transform(X).to_numpy()
    pl = index_groups(train["player_id"], df["player_id"])
    tm = index_groups(train["team"], df["team"])
    return Z, pl, tm


def step_bayes() -> None:
    import json
    import time

    import numpy as np
    import pandas as pd

    from src.futbol.bayes_pass import diagnostics, fit_hierarchical, predict_proba
    from src.futbol.evaluate import metrics, paired_bootstrap, split_by_match

    df = pd.read_parquet("data/processed/passes.parquet")
    tr, te = split_by_match(df)
    Z, pl, tm = _bayes_inputs(df, tr)
    y = df["success"].to_numpy()

    # Hız kapısı: 10 bin pasla 200+200 iterasyon, tam veriye doğrusal ölçek.
    rng = np.random.default_rng(2026)
    sub = rng.choice(tr, size=min(10_000, len(tr)), replace=False)
    t0 = time.time()
    fit_hierarchical(Z[sub], y[sub], pl[sub], tm[sub], draws=200, tune=200)
    est_h = (time.time() - t0) * (len(tr) / len(sub)) * (3000 / 400) / 3600
    fit_rows = tr
    if est_h > 3:
        fit_rows = np.sort(rng.choice(tr, size=50_000, replace=False))
    print(f"tahmini süre {est_h:.2f} saat; fit {len(fit_rows)} pasla", flush=True)

    t0 = time.time()
    idata = fit_hierarchical(Z[fit_rows], y[fit_rows], pl[fit_rows], tm[fit_rows], tune=2000, chains=4)
    idata.to_netcdf("models/bayes_pass.nc")  # tanıdan önce kaydet
    diag = diagnostics(idata)
    diag.update({"fit_rows": int(len(fit_rows)), "train_rows": int(len(tr)), "est_hours": est_h,
                 "tune": 2000, "chains": 4, "minutes": (time.time() - t0) / 60})
    print(diag, flush=True)
    json.dump(diag, open("models/bayes_diag.json", "w"), indent=1)

    p = predict_proba(idata, Z[te], pl[te], tm[te])
    pd.DataFrame({"event_id": df["event_id"].to_numpy()[te], "p_bayes": p}).to_parquet(
        "models/bayes_test_preds.parquet", index=False)

    base = pd.read_parquet("models/baseline_test_preds.parquet")
    assert (base["event_id"].to_numpy() == df["event_id"].to_numpy()[te]).all()
    base["p_bayes"] = p
    rows = [{"model": m, **metrics(base.y, base[f"p_{m}"])} for m in ["null", "logistic", "hgb", "bayes"]]
    for a, b in [("bayes", "logistic"), ("hgb", "logistic"), ("bayes", "hgb")]:
        r = paired_bootstrap(base.y, base[f"p_{a}"], base[f"p_{b}"], base.match_id)
        rows.append({"model": f"{a}-{b}", "log_loss": r["diff"], "lo": r["lo"], "hi": r["hi"]})
    out = pd.DataFrame(rows)
    out.to_csv("models/test_metrics.csv", index=False)
    print(out.round(4).to_string())


def _fit_bayes_full(df, nc_path: str, diag_path: str):
    """Tüm paslarla hiyerarşik Bayes modeli; (idata, tanı)."""
    import json
    import time

    import numpy as np

    from src.futbol.bayes_pass import diagnostics, fit_hierarchical

    Z, pl, tm = _bayes_inputs(df, np.arange(len(df)))
    t0 = time.time()
    idata = fit_hierarchical(Z, df["success"].to_numpy(), pl, tm, tune=2000, chains=4)
    idata.to_netcdf(nc_path)
    diag = diagnostics(idata)
    diag.update({"fit_rows": int(len(df)), "tune": 2000, "chains": 4, "minutes": (time.time() - t0) / 60})
    json.dump(diag, open(diag_path, "w"), indent=1)
    print(diag, flush=True)
    return idata, diag


def step_bayes_full() -> None:
    """Sıralama için son model: tüm paslarla (test değerlendirmesi step_bayes'te kaldı)."""
    import pandas as pd

    _fit_bayes_full(pd.read_parquet("data/processed/passes.parquet"), "models/bayes_pass_full.nc",
                    "models/bayes_full_diag.json")


def step_value() -> None:
    from pathlib import Path

    import arviz as az
    import numpy as np
    import pandas as pd

    from src.futbol.bayes_pass import player_effects, predict_proba
    from src.futbol.evaluate import oof_hgb
    from src.futbol.value import expected_value, passer_table, realized_value

    df = pd.read_parquet("data/processed/passes.parquet")
    tr = np.arange(len(df))  # son model tüm paslarla kuruldu
    Z, pl, tm = _bayes_inputs(df, tr)
    idata = az.from_netcdf("models/bayes_pass_full.nc")
    grid = np.load("models/xt_grid.npy")
    p = predict_proba(idata, Z, pl, tm)
    p_hgb = oof_hgb(df)  # değer hesabı: kalibrasyonu daha iyi, maç dışı tahmin
    args = (df.x, df.y, df.end_x, df.end_y, grid)
    vals = pd.DataFrame({"event_id": df.event_id, "match_id": df.match_id, "player": df.player,
                         "team": df.team, "p_bayes": p, "p_hgb": p_hgb, "ev": expected_value(p_hgb, *args),
                         "realized": realized_value(df.success, *args)})
    vals.to_parquet("models/pass_values.parquet", index=False)

    train = df.iloc[tr]
    ids = pd.Index(pd.unique(train["player_id"]))
    names = train.drop_duplicates("player_id").set_index("player_id")["player"]
    eff = player_effects(idata, ids)
    eff["player"] = names.reindex(ids).to_numpy()
    table = passer_table(vals, eff, min_passes=200)
    Path("reports/tables").mkdir(parents=True, exist_ok=True)
    table.to_csv("reports/tables/passers.csv", index=False)
    passer_table(vals, eff, min_passes=1).to_csv("reports/tables/passers_all.csv", index=False)
    print(table.head(15).round(3).to_string())


def step_losses() -> None:
    from pathlib import Path

    from src.futbol.possessions import build_loss_table
    from src.futbol.statsbomb import match_ids

    df = build_loss_table(match_ids())
    out = Path("data/processed/losses.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    r5 = ((df.event == 1) & (df["T"] <= 5)).mean()
    print(f"{len(df)} kayip, {df.match_id.nunique()} mac, olay orani {df.event.mean():.3f}, "
          f"5 sn geri kazanma {r5:.3f}, cerceve payi {df.has_frame.mean():.3f}")
    print(df.censor.value_counts(normalize=True).round(3).to_string())
    print(df["T"].describe().round(2).to_string())


def _hazard_inputs(f, train_rows):
    """Standartlaştırılmış değişkenler ve takım indeksleri kayıp tablosuna eklenir (eğitim satırlarına göre)."""
    from src.futbol.bayes_pass import index_groups
    from src.futbol.survival import HAZARD_FEATURES, hazard_design

    X = hazard_design(f)
    tr = X.iloc[train_rows]
    Z = (X - tr.mean()) / tr.std(ddof=0).replace(0, 1.0)
    g = f.copy()
    for c in HAZARD_FEATURES:
        g["z_" + c] = Z[c].to_numpy()
    g["press_idx"] = index_groups(f.iloc[train_rows]["team"], f["team"])
    g["escape_idx"] = index_groups(f.iloc[train_rows]["opponent"], f["opponent"])
    return g


def _fit_on(pp):
    from src.futbol.survival import HAZARD_FEATURES, fit_hazard

    Zc = ["z_" + c for c in HAZARD_FEATURES]
    return fit_hazard(pp[Zc].to_numpy(), pp["bin"].to_numpy(), pp["press_idx"].to_numpy(),
                      pp["escape_idx"].to_numpy(), pp["y"].to_numpy())


def step_hazard() -> None:
    import json
    import time

    import pandas as pd

    from src.futbol.evaluate import metrics, paired_bootstrap, split_by_match
    from src.futbol.survival import HAZARD_FEATURES, hazard_diagnostics, person_period, predict_hazard

    f = pd.read_parquet("data/processed/losses.parquet")
    f = f[f.has_frame].reset_index(drop=True)
    tr, te = split_by_match(f)
    g = _hazard_inputs(f, tr)
    pp_tr, pp_te = person_period(g.iloc[tr]), person_period(g.iloc[te])
    t0 = time.time()
    idata = _fit_on(pp_tr)
    idata.to_netcdf("models/hazard.nc")
    diag = hazard_diagnostics(idata)
    diag.update({"losses": int(len(tr)), "rows": int(len(pp_tr)), "minutes": (time.time() - t0) / 60})
    json.dump(diag, open("models/hazard_diag.json", "w"), indent=1)
    print(diag, flush=True)

    Zc = ["z_" + c for c in HAZARD_FEATURES]
    h = predict_hazard(idata, pp_te[Zc].to_numpy(), pp_te["bin"].to_numpy(), pp_te["press_idx"].to_numpy(),
                       pp_te["escape_idx"].to_numpy())
    base = pp_tr.groupby("bin")["y"].mean()
    h0 = base.reindex(pp_te["bin"]).to_numpy()
    y = pp_te["y"].to_numpy()
    r = paired_bootstrap(y, h, h0, pp_te["match_id"].to_numpy())
    out = pd.DataFrame([
        {"model": "full", **metrics(y, h)},
        {"model": "baseline_bins", **metrics(y, h0)},
        {"model": "full-baseline", "log_loss": r["diff"], "lo": r["lo"], "hi": r["hi"]},
    ])
    out.to_csv("models/hazard_test.csv", index=False)
    print(out.round(5).to_string())
    print(f"egitim {len(tr)} kayip / {g.iloc[tr].match_id.nunique()} mac, test {len(te)} / {g.iloc[te].match_id.nunique()}")


def step_hazard_full(sensitivity: bool = False) -> None:
    import json
    import time
    from pathlib import Path

    import numpy as np
    import pandas as pd

    from src.futbol.survival import (hazard_diagnostics, loser_restart_as_regain, person_period, regain_within,
                                     team_table)

    allf = pd.read_parquet("data/processed/losses.parquet")
    if sensitivity:
        allf = loser_restart_as_regain(allf)
    sfx = "_sens" if sensitivity else ""
    f = allf[allf.has_frame].reset_index(drop=True)
    rows = np.arange(len(f))
    g = _hazard_inputs(f, rows)
    pp = person_period(g)
    t0 = time.time()
    idata = _fit_on(pp)
    idata.to_netcdf(f"models/hazard_full{sfx}.nc")
    diag = hazard_diagnostics(idata)
    diag.update({"losses": int(len(f)), "rows": int(len(pp)), "minutes": (time.time() - t0) / 60})
    json.dump(diag, open(f"models/hazard_full{sfx}_diag.json", "w"), indent=1)
    print(diag, flush=True)

    press = team_table(idata, pd.Index(pd.unique(f["team"])), "press")
    esc = team_table(idata, pd.Index(pd.unique(f["opponent"])), "escape")
    raw = allf.groupby("team").apply(lambda d: pd.Series({
        "n_losses": len(d), "regain5": regain_within(d, 5.0), "counterpress_share": d["counterpress"].mean()}),
        include_groups=False).reset_index()
    t = press.merge(esc, on="team", suffixes=("_press", "_escape")).merge(raw, on="team")
    t = t.sort_values("mean_press", ascending=False).reset_index(drop=True)
    Path("reports/tables").mkdir(parents=True, exist_ok=True)
    t.to_csv(f"reports/tables/press_teams{sfx}.csv", index=False)
    print(t.head(10).round(3).to_string())


def step_metrica_download() -> None:
    from src.futbol.metrica import download, load_game

    download()
    for n in (1, 2):
        tr, ev = load_game(n)
        print(f"maç {n}: {len(tr)} kare, devreler {sorted(tr.period.unique())}, "
              f"{sum(c.endswith('_x') for c in tr.columns) - 1} oyuncu sütunu, top NaN {tr.ball_x.isna().mean():.3f}")
        print(ev.groupby(["type"]).size().to_string())


def step_pc_metrica() -> None:
    import json
    from pathlib import Path

    import numpy as np
    import pandas as pd

    from src.futbol.kinematics import add_velocities, attack_direction, goalkeepers
    from src.futbol.metrica import load_game
    from src.futbol.pc_eval import compare, pass_attempts, pc_versions, visible_x_extent
    from src.futbol.statsbomb import load_frames, match_ids

    ext = np.concatenate([visible_x_extent(load_frames(m) or []) for m in match_ids()[:20]])
    extent = float(np.median(ext))
    Path("reports/tables").mkdir(parents=True, exist_ok=True)
    json.dump({"median_m": extent, "q25_m": float(np.quantile(ext, .25)), "q75_m": float(np.quantile(ext, .75)),
               "n_frames": int(len(ext))}, open("reports/tables/visible_extent.json", "w"), indent=1)
    print(f"görünür alan x açıklığı medyanı {extent:.1f} m ({len(ext)} çerçeve)")

    parts = []
    for n in (1, 2, 3):
        tr, ev = load_game(n)
        tr = add_velocities(tr)
        keepers = goalkeepers(tr)
        dirs = {(t, p): attack_direction(tr, t, p) for t in ("H", "A") for p in tr["period"].unique()}
        pa = pass_attempts(ev)
        rows, skipped = [], 0
        for _, r in pa.iterrows():
            out = pc_versions(tr, r, keepers, extent, dirs[(r["team"], r["period"])])
            if out is None:
                skipped += 1
                continue
            rows.append(r.to_dict() | out)
        df = pd.DataFrame(rows)
        df.insert(0, "match", n)
        parts.append(df)
        print(f"maç {n}: {len(pa)} pas denemesi, {skipped} atlandı (top konumu yok), başarı {df.success.mean():.3f}")
    allp = pd.concat(parts, ignore_index=True)
    allp.to_parquet("data/processed/metrica_passes.parquet", index=False)
    t = compare(allp)
    t.to_csv("reports/tables/pc_comparison.csv", index=False)
    print(f"toplam {len(allp)} pas, başarı {allp.success.mean():.3f}")
    print(t.round(4).to_string())


def step_pc_press() -> None:
    import json

    import numpy as np
    import pandas as pd

    from src.futbol.kinematics import add_velocities, goalkeepers
    from src.futbol.metrica import load_game
    from src.futbol.pc_press import control_change, metrica_losses

    parts = []
    for n in (1, 2, 3):
        tr, ev = load_game(n)
        tr = add_velocities(tr)
        keepers = goalkeepers(tr)
        L = metrica_losses(ev)
        L["change"] = [control_change(tr, r, keepers) for _, r in L.iterrows()]
        L.insert(0, "match", n)
        parts.append(L)
        print(f"maç {n}: {len(L)} kayıp, 5 sn geri kazanma {L.regained5.mean():.3f}, ölçülemeyen {L.change.isna().sum()}")
    allL = pd.concat(parts, ignore_index=True)
    allL.to_parquet("data/processed/metrica_losses.parquet", index=False)
    ok = allL.dropna(subset=["change"])
    rng = np.random.default_rng(2026)
    rows = []
    for g, d in ok.groupby("regained5"):
        x = d["change"].to_numpy(float)
        boots = rng.choice(x, (2000, len(x))).mean(1)
        rows.append({"regained5": int(g), "n": len(x), "mean_change": x.mean(),
                     "lo": np.quantile(boots, .025), "hi": np.quantile(boots, .975)})
    # Duyarlılık: ilk 2 sn içinde geri kazanılanlarda değişim topun kendisi geri geldiği için mekanik olarak artar;
    # yalnız 2–5 sn arasında geri kazanılanlar.
    late = ok[(ok.regained5 == 1) & (ok.t_regain > 2.0)]["change"].to_numpy(float)
    boots = rng.choice(late, (2000, len(late))).mean(1)
    rows.append({"regained5": "2-5s", "n": len(late), "mean_change": late.mean(),
                 "lo": np.quantile(boots, .025), "hi": np.quantile(boots, .975)})
    t = pd.DataFrame(rows)
    t.to_csv("reports/tables/metrica_press.csv", index=False)
    ex = ok[(ok.regained5 == 1) & (ok.t_regain > 2.0)].sort_values(["change", "match", "t0_frame"], ascending=[False, True, True]).iloc[0]
    json.dump({"match": int(ex["match"]), "t0_frame": int(ex["t0_frame"]), "period": int(ex["period"]),
               "loser": ex["loser"], "change": float(ex["change"])},
              open("reports/tables/metrica_press_example.json", "w"), indent=1)
    print(t.round(3).to_string())
    print("örnek:", ex.to_dict())


def step_gsr_download() -> None:
    """SoccerNet-GSR: etiketler ve örnek kareler (train/valid her 10., test her 5. kare), HTTP Range ile."""
    from src.futbol.gsr import download

    for split in ("train", "valid", "test"):
        print(download(split), flush=True)


def step_cv_export() -> None:
    """YOLO veri setleri (train/valid; dedektör ve anahtar nokta). Kareler sabit bağlantıyla, kopyalanmadan."""
    from src.futbol.cv_models import export_yolo

    for kind in ("det", "kp"):
        for split in ("train", "valid"):
            export_yolo(split, kind)


def step_cv_train_det() -> None:
    import torch

    from src.futbol.cv_models import train_detector

    print("CUDA:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-", flush=True)
    train_detector()


def step_cv_train_kp() -> None:
    from src.futbol.cv_models import train_keypoints

    train_keypoints()


def step_cv_infer() -> None:
    """valid ve test: COCO hazır model, ince ayarlı dedektör (izlemesiz ve ByteTrack'li), anahtar nokta modeli."""
    import time

    from src.futbol.cv_models import WEIGHTS, _imgsz, run_detections, run_keypoints

    det, kp = WEIGHTS / "det.pt", WEIGHTS / "kp.pt"
    sz_det, sz_kp = _imgsz(det, 1280), _imgsz(kp, 960)
    for split in ("valid", "test"):
        t0 = time.time()
        run_detections(split, "coco", "yolo11s.pt", classes=[0], imgsz=sz_det)
        run_detections(split, "ft", det, imgsz=sz_det)
        run_detections(split, "ft_track", det, tracker=True, imgsz=sz_det)
        run_keypoints(split, kp, imgsz=sz_kp)
        print(f"{split}: {(time.time() - t0) / 60:.1f} dk", flush=True)


def _cv_load(split):
    import pandas as pd

    from src.futbol.gsr import sample_frames

    gt = pd.read_parquet(f"data/processed/gsr_{split}_persons.parquet")
    gt = gt[gt.frame.isin(sample_frames(split))].reset_index(drop=True)
    dets = {n: pd.read_parquet(f"data/processed/cv_{split}_{n}_dets.parquet") for n in ("coco", "ft", "ft_track")}
    kp = pd.read_parquet(f"data/processed/cv_{split}_kp.parquet")
    return gt, dets, kp


def _gt_as_pred(gt):
    g = gt[gt.role.isin(["player", "goalkeeper"])].copy()
    g["cls"], g["conf"], g["track_id"] = (g.role == "goalkeeper").astype(int), 1.0, -1
    return g[["clip", "frame", "x", "y", "w", "h", "cls", "conf", "track_id", "foot_u", "foot_v"]].reset_index(drop=True)


def step_cv_eval() -> None:
    """valid: dedektör ve anahtar nokta eşikleri, yumuşatma seçimi. test: senaryolar A, B, C (+ COCO) bir kez."""
    import json
    from pathlib import Path

    import numpy as np
    import pandas as pd

    from src.futbol.cv_eval import (assign_teams, build_h, errors_table, project, select_conf_det, smooth_tracks,
                                    summary)
    from src.futbol.gsr import RAW

    def players(d, thr):
        return d[d.cls.isin([0, 1]) & (d.conf >= thr)].reset_index(drop=True)

    def med(err):
        m = err[err.matched]
        return float(np.median(np.hypot(m.e_along, m.e_depth))) if len(m) else np.nan

    # --- valid: seçimler
    gt, dets, kp = _cv_load("valid")
    thr_ft, tab_ft = select_conf_det(gt, dets["ft"][dets["ft"].cls.isin([0, 1])])
    thr_coco, tab_coco = select_conf_det(gt, dets["coco"])
    print("dedektör eşiği ft", thr_ft, "coco", thr_coco, flush=True)
    kp_rows = []
    for c in np.round(np.arange(0.3, 0.91, 0.1), 1):
        err, fr = errors_table(gt, players(dets["ft"], thr_ft), build_h("own", kp, c), "B")
        kp_rows.append({"conf_min": float(c), "median_error": med(err), "calib_fail": float(1 - fr.calib_ok.mean()),
                        "miss": float(1 - err.matched.mean())})
    kp_tab = pd.DataFrame(kp_rows)
    ok = kp_tab[kp_tab.calib_fail <= kp_tab.calib_fail.min() + 0.05]
    kp_thr = float(ok.loc[ok.median_error.idxmin(), "conf_min"])
    print(kp_tab.round(3).to_string(), flush=True)
    print("anahtar nokta eşiği", kp_thr, flush=True)
    H_own = build_h("own", kp, kp_thr)
    tr = project(players(dets["ft_track"], thr_ft), H_own)
    e_raw, _ = errors_table(gt, tr, H_own, "B")
    e_sm, _ = errors_table(gt, smooth_tracks(tr), H_own, "B")
    smooth = med(e_sm) < med(e_raw)
    print(f"yumuşatma: ham {med(e_raw):.3f} m, yumuşatılmış {med(e_sm):.3f} m -> {smooth}", flush=True)
    sel = {"thr_ft": thr_ft, "thr_coco": thr_coco, "kp_conf_min": kp_thr, "smooth": bool(smooth),
           "median_track_raw": med(e_raw), "median_track_smooth": med(e_sm), "kp_table": kp_rows,
           "det_table_ft": tab_ft.to_dict("records"), "det_table_coco": tab_coco.to_dict("records")}
    Path("reports/tables").mkdir(parents=True, exist_ok=True)
    json.dump(sel, open("reports/tables/cv_selection.json", "w"), indent=1)

    # --- test: tek ölçüm
    gt, dets, kp = _cv_load("test")
    H_or, H_own = build_h("oracle", gt), build_h("own", kp, kp_thr)
    img = lambda c, f: RAW / "test" / c / f"{f:06d}.jpg"  # noqa: E731
    ft = players(dets["ft_track"] if smooth else dets["ft"], thr_ft)
    coco = dets["coco"][dets["coco"].conf >= thr_coco].reset_index(drop=True)
    team_ft, team_coco = assign_teams(ft, gt, img), assign_teams(coco, gt, img)
    runs = {"A": (ft, H_or, team_ft), "B": (ft, H_own, team_ft), "C": (_gt_as_pred(gt), H_own, None),
            "A_coco": (coco, H_or, team_coco), "B_coco": (coco, H_own, team_coco)}
    errs, frames = [], []
    for sc, (pred, H, team) in runs.items():
        pr = project(pred, H)
        if smooth and sc in ("A", "B"):
            pr = smooth_tracks(pr)
        e, f = errors_table(gt, pr, H, sc, team=team)
        errs.append(e)
        frames.append(f)
        e.to_parquet(f"data/processed/cv_errors_{sc}.parquet", index=False)
        f.to_parquet(f"data/processed/cv_frames_{sc}.parquet", index=False)
        print(sc, f"medyan {med(e):.3f} m, kaçırma {1 - e.matched.mean():.3f}", flush=True)
    err, fr = pd.concat(errs, ignore_index=True), pd.concat(frames, ignore_index=True)
    summ = summary(err, fr)
    summ.to_csv("reports/tables/cv_summary.csv", index=False)
    by_depth = []
    for b, eb in err.groupby("depth_bin"):
        s = summary(eb, fr, n_boot=500)
        s = s[s.metric.isin(["median_error_m", "mean_error_m", "miss_rate"])].assign(depth_bin=int(b))
        for sc, es in eb.groupby("scenario"):
            m = es[es.matched]
            s.loc[s.scenario == sc, "depth_bias_m"] = float(m.e_depth.mean()) if len(m) else np.nan
            s.loc[s.scenario == sc, "n_gt"] = len(es)
        by_depth.append(s)
    pd.concat(by_depth, ignore_index=True).to_csv("reports/tables/cv_error_by_depth.csv", index=False)
    print(summ.pivot(index="metric", columns="scenario", values="value").round(3).to_string())


def step_cv_noise() -> None:
    """Senaryo A ve B hatalarından gürültü modelleri; 360'ta yakın kenar yedek kuralının payı (ilk 20 maç)."""
    import json

    import numpy as np
    import pandas as pd

    from src.futbol.noise import fit_noise, near_side_360
    from src.futbol.statsbomb import load_frames, match_ids

    for sc in ("A", "B"):
        m = fit_noise(pd.read_parquet(f"data/processed/cv_errors_{sc}.parquet"),
                      pd.read_parquet(f"data/processed/cv_frames_{sc}.parquet"))
        json.dump(m.to_json(), open(f"models/noise_{sc}.json", "w"), indent=1)
        print(sc, json.dumps(m.to_json()), flush=True)
    rng = np.random.default_rng(2026)
    n = fb = 0
    for mid in match_ids()[:20]:
        for f in load_frames(mid) or []:
            n += 1
            fb += near_side_360(f.get("visible_area"), rng)[1]
    print(f"360 yakın kenar yedek kural payı: {fb / n:.3f} ({n} çerçeve)", flush=True)


R_NOISE = 8


def step_cv_propagate() -> None:
    """Senaryo A ve B gürültüsüyle 360 çerçevelerini R kez boz; temiz eğitimli modellerle tahmin ve sıralama değişimi."""
    import time

    import numpy as np
    import pandas as pd
    from sklearn.metrics import log_loss, roc_auc_score
    from sklearn.model_selection import GroupKFold

    from src.futbol.evaluate import fit_hgb, fit_logistic, split_by_match
    from src.futbol.features import design_matrix
    from src.futbol.noise import NoiseModel
    from src.futbol.propagate import GEOM_COLS, above_expected, noisy_features, ranking_change
    from src.futbol.statsbomb import load_frames

    import json

    df = pd.read_parquet("data/processed/passes.parquet")
    models = {sc: NoiseModel.from_json(json.load(open(f"models/noise_{sc}.json"))) for sc in ("A", "B")}
    store = {sc: [] for sc in models}
    t0 = time.time()
    for k, (mid, g) in enumerate(df.groupby("match_id", sort=True)):
        frames = {f["event_uuid"]: f for f in load_frames(int(mid)) or []}
        for si, (sc, m) in enumerate(models.items()):
            for r in range(R_NOISE):
                rng = np.random.default_rng([2026, si, r, int(mid)])
                out = noisy_features(g, frames, m, rng)[["event_id", *GEOM_COLS]].assign(draw=r)
                store[sc].append(out)
        if k % 10 == 0:
            print(f"maç {k + 1}: {(time.time() - t0) / 60:.1f} dk", flush=True)
    noisy = {}
    for sc in models:
        noisy[sc] = pd.concat(store[sc], ignore_index=True)
        noisy[sc].to_parquet(f"data/processed/noisy_features_{sc}.parquet", index=False)

    tr, te = split_by_match(df)
    X, y = design_matrix(df), df["success"].to_numpy()
    fitted = {"logistic": fit_logistic(X.iloc[tr], y[tr]), "hgb": fit_hgb(X.iloc[tr], y[tr])}
    folds = list(GroupKFold(n_splits=5).split(X, groups=df["match_id"]))
    fold_models = [fit_hgb(X.iloc[a], y[a]) for a, _ in folds]

    def oof(Xn):
        p = np.empty(len(Xn))
        for (_, b), mdl in zip(folds, fold_models):
            p[b] = mdl.predict_proba(Xn.iloc[b])[:, 1]
        return p

    clean_test = {n: m.predict_proba(X.iloc[te])[:, 1] for n, m in fitted.items()}
    p0 = oof(X)
    rank0 = above_expected(df, p0)
    rows = []
    for sc in models:
        for r in range(R_NOISE):
            nf = noisy[sc][noisy[sc].draw == r].set_index("event_id").loc[df["event_id"], GEOM_COLS]
            dn = df.copy()
            dn[GEOM_COLS] = nf.to_numpy()
            Xn = design_matrix(dn)
            res = {"scenario": sc, "draw": r}
            for n, mdl in fitted.items():
                pn = mdl.predict_proba(Xn.iloc[te])[:, 1]
                res[f"{n}_logloss_change"] = log_loss(y[te], pn) - log_loss(y[te], clean_test[n])
                res[f"{n}_auc_change"] = roc_auc_score(y[te], pn) - roc_auc_score(y[te], clean_test[n])
                res[f"{n}_mean_abs_dp"] = float(np.abs(pn - clean_test[n]).mean())
            rc = ranking_change(rank0, above_expected(dn, oof(Xn)))
            res.update({"rank_spearman": rc["spearman"], "rank_top20_overlap": rc["top_overlap"],
                        "n_players": rc["n_players"]})
            rows.append(res)
            print(res, flush=True)
    draws = pd.DataFrame(rows)
    draws.to_csv("reports/tables/cv_propagation_draws.csv", index=False)
    long = draws.melt(id_vars=["scenario", "draw"], var_name="measure").groupby(["scenario", "measure"]).value
    table = pd.DataFrame({"mean": long.mean(), "mc_se": long.std(ddof=1) / np.sqrt(R_NOISE),
                          "min": long.min(), "max": long.max()}).reset_index()
    table.to_csv("reports/tables/cv_propagation.csv", index=False)
    print(table.round(4).to_string())


def step_cv_bayes_noisy() -> None:
    """Senaryo B'nin 1. bozulmuş kopyasıyla tüm paslarda Bayes modeli; oyuncu etkileri temiz modelle karşılaştırılır."""
    import json

    import arviz as az
    import numpy as np
    import pandas as pd
    from scipy.stats import spearmanr

    from src.futbol.bayes_pass import player_effects
    from src.futbol.propagate import GEOM_COLS

    df = pd.read_parquet("data/processed/passes.parquet")
    nf = pd.read_parquet("data/processed/noisy_features_B.parquet")
    nf = nf[nf.draw == 0].set_index("event_id").loc[df["event_id"], GEOM_COLS]
    dn = df.copy()
    dn[GEOM_COLS] = nf.to_numpy()
    idata, diag = _fit_bayes_full(dn, "models/bayes_noisy.nc", "models/bayes_noisy_diag.json")
    clean = az.from_netcdf("models/bayes_pass_full.nc")
    ids = pd.Index(pd.unique(df["player_id"]))
    counts = df.groupby("player_id").size()
    keep = ids[counts.reindex(ids).to_numpy() >= 200]
    e0, e1 = player_effects(clean, ids).set_index(ids), player_effects(idata, ids).set_index(ids)
    out = {"spearman_players_200": float(spearmanr(e0.loc[keep, "mean"], e1.loc[keep, "mean"])[0]),
           "n_players": int(len(keep)),
           "sigma_player": [float(clean.posterior["sigma_player"].mean()), float(idata.posterior["sigma_player"].mean())],
           "sigma_team": [float(clean.posterior["sigma_team"].mean()), float(idata.posterior["sigma_team"].mean())],
           **{k: diag[k] for k in ("rhat_max", "ess_bulk_min", "minutes")}}
    json.dump(out, open("reports/tables/cv_bayes_noisy.json", "w"), indent=1)
    print(out, flush=True)


def step_site() -> None:
    """Web sitesi verisi: site/data.js."""
    from src.futbol.site_data import build

    build()


STEPS = {"download": step_download, "passes": step_passes, "xt": step_xt, "baselines": step_baselines,
         "bayes": step_bayes, "bayes_full": step_bayes_full, "value": step_value, "losses": step_losses, "hazard": step_hazard, "hazard_full": step_hazard_full,
         "hazard_sens": lambda: step_hazard_full(sensitivity=True), "metrica_download": step_metrica_download,
         "pc_metrica": step_pc_metrica, "pc_press": step_pc_press, "gsr_download": step_gsr_download,
         "cv_export": step_cv_export, "cv_train_det": step_cv_train_det, "cv_train_kp": step_cv_train_kp,
         "cv_infer": step_cv_infer, "cv_eval": step_cv_eval,
         "cv_noise": step_cv_noise, "cv_propagate": step_cv_propagate, "cv_bayes_noisy": step_cv_bayes_noisy, "site": step_site}


def main(argv: list[str]) -> None:
    if len(argv) != 1 or argv[0] not in STEPS:
        raise SystemExit(f"Kullanım: py -m src.futbol.run {{{'|'.join(STEPS)}}}")
    STEPS[argv[0]]()


if __name__ == "__main__":
    main(sys.argv[1:])
