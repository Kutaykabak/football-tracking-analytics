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


STEPS = {"download": step_download, "passes": step_passes, "xt": step_xt, "baselines": step_baselines}


def main(argv: list[str]) -> None:
    if len(argv) != 1 or argv[0] not in STEPS:
        raise SystemExit(f"Kullanım: py -m src.futbol.run {{{'|'.join(STEPS)}}}")
    STEPS[argv[0]]()


if __name__ == "__main__":
    main(sys.argv[1:])
