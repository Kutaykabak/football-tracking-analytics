"""Metrica Sports örnek verisi (3 maç): indirme ve ortak şemaya okuma.

Şema: metre, köken sol alt köşe, saha 105 x 68. İzleme tablosunun dizini `frame`; sütunlar `period`, `time`,
`{H|A}_{id}_x`, `{H|A}_{id}_y`, `ball_x`, `ball_y`. Olaylar: `team` ("H"/"A"), `type`, `subtype`, `period`,
`start_frame`, `end_frame`, `from`, `to`, `x0, y0, x1, y1`. `from`/`to` izleme sütunlarındaki oyuncu kimliğidir
(1–2. maç forma no, 3. maç Metrica oyuncu kimliği): pası atanın sütunu `f"{team}_{from}_x"`.
Kaynak: Metrica Sports sample data (github.com/metrica-sports/sample-data).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import requests

RAW = Path("data/raw/metrica")
BASE_URL = "https://raw.githubusercontent.com/metrica-sports/sample-data/master/data"
LENGTH, WIDTH, FPS = 105.0, 68.0, 25

_CSV_FILES = ["RawTrackingData_Home_Team.csv", "RawTrackingData_Away_Team.csv", "RawEventsData.csv"]
_EPTS_FILES = ["tracking.txt", "metadata.xml", "events.json"]
EVENT_COLUMNS = ["team", "type", "subtype", "period", "start_frame", "end_frame", "from", "to",
                 "x0", "y0", "x1", "y1"]


def _files(n: int) -> list[str]:
    return [f"Sample_Game_{n}_{f}" for f in (_CSV_FILES if n in (1, 2) else _EPTS_FILES)]


def download(games=(1, 2, 3), root: Path = RAW) -> None:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    s = requests.Session()
    for n in games:
        for name in _files(n):
            path = root / name
            if not path.exists():
                r = s.get(f"{BASE_URL}/Sample_Game_{n}/{name}", timeout=120)
                r.raise_for_status()
                path.write_bytes(r.content)
            print(f"{name}: {path.stat().st_size / 1e6:.1f} MB")


def to_metres(x, y):
    return np.asarray(x, float) * LENGTH, (1.0 - np.asarray(y, float)) * WIDTH


def read_tracking_csv(path, prefix: str) -> pd.DataFrame:
    raw = pd.read_csv(path, skiprows=2)
    cols = list(raw.columns)
    out = pd.DataFrame({"period": raw["Period"].astype(int).to_numpy(), "time": raw["Time [s]"].to_numpy()},
                       index=pd.Index(raw["Frame"].astype(int).to_numpy(), name="frame"))
    for i, c in enumerate(cols):
        if c.startswith("Player") or c == "Ball":
            name = "ball" if c == "Ball" else f"{prefix}_{c[len('Player'):]}"
            x, y = to_metres(raw[c].to_numpy(), raw[cols[i + 1]].to_numpy())
            out[name + "_x"], out[name + "_y"] = x, y
    return out


def read_events_csv(path) -> pd.DataFrame:
    raw = pd.read_csv(path)
    ev = pd.DataFrame({
        "team": raw["Team"].map({"Home": "H", "Away": "A"}),
        "type": raw["Type"], "subtype": raw["Subtype"].fillna(""), "period": raw["Period"].astype(int),
        "start_frame": raw["Start Frame"].astype(int), "end_frame": raw["End Frame"].astype(int),
        "from": raw["From"].fillna("").str.removeprefix("Player"),
        "to": raw["To"].fillna("").str.removeprefix("Player"),
    })
    ev["x0"], ev["y0"] = to_metres(raw["Start X"], raw["Start Y"])
    ev["x1"], ev["y1"] = to_metres(raw["End X"], raw["End Y"])
    return ev[EVENT_COLUMNS]


def load_game(n: int, root: Path = RAW) -> tuple[pd.DataFrame, pd.DataFrame]:
    root = Path(root)
    if n in (1, 2):
        home = read_tracking_csv(root / f"Sample_Game_{n}_RawTrackingData_Home_Team.csv", "H")
        away = read_tracking_csv(root / f"Sample_Game_{n}_RawTrackingData_Away_Team.csv", "A")
        tr = home.join(away.drop(columns=["period", "time", "ball_x", "ball_y"]))
        return tr, read_events_csv(root / f"Sample_Game_{n}_RawEventsData.csv")
    if n == 3:
        return _load_game3(root)
    raise ValueError(f"Bilinmeyen maç: {n}")


def _subtype(sub) -> str:
    if not sub:
        return ""
    return "-".join(x["name"] for x in (sub if isinstance(sub, list) else [sub]))


def _read_events_json(path, team_map: dict[str, str]) -> pd.DataFrame:
    import json

    data = json.loads(Path(path).read_text(encoding="utf-8"))["data"]
    rows = []
    for e in data:
        st, en = e.get("start") or {}, e.get("end") or {}
        rows.append({
            "team": team_map[e["team"]["id"]], "type": e["type"]["name"], "subtype": _subtype(e.get("subtypes")),
            "period": int(e["period"]), "start_frame": int(st.get("frame") or 0),
            "end_frame": int(en.get("frame") or 0),
            "from": (e.get("from") or {}).get("id", ""), "to": (e.get("to") or {}).get("id", ""),
            "sx": st.get("x"), "sy": st.get("y"), "ex": en.get("x"), "ey": en.get("y"),
        })
    ev = pd.DataFrame(rows)
    ev["x0"], ev["y0"] = to_metres(ev.pop("sx"), ev.pop("sy"))
    ev["x1"], ev["y1"] = to_metres(ev.pop("ex"), ev.pop("ey"))
    return ev[EVENT_COLUMNS]


def _load_game3(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """İzleme kloppy ile (EPTS), olaylar JSON'dan doğrudan; izleme ilk okumada parquet'e önbelleklenir."""
    cache = Path("data/processed/metrica_game3_tracking.parquet")
    meta = root / "Sample_Game_3_metadata.xml"
    from kloppy import metrica

    if cache.exists():
        tr = pd.read_parquet(cache)
        teams = {"FIFATMA": "H", "FIFATMB": "A"}
    else:
        ds = metrica.load_tracking_epts(meta_data=str(meta), raw_data=str(root / "Sample_Game_3_tracking.txt"),
                                        coordinates="metrica")
        teams = {t.team_id: ("H" if str(t.ground).lower().endswith("home") else "A") for t in ds.metadata.teams}
        side = {p.player_id: teams[t.team_id] for t in ds.metadata.teams for p in t.players}
        df = ds.to_df()
        tr = pd.DataFrame({"period": df["period_id"].astype(int).to_numpy(),
                           "time": df["timestamp"].dt.total_seconds().to_numpy()},
                          index=pd.Index(df["frame_id"].astype(int).to_numpy(), name="frame"))
        tr["ball_x"], tr["ball_y"] = to_metres(df["ball_x"].astype(float), df["ball_y"].astype(float))
        for pid, t in side.items():
            if f"{pid}_x" in df:
                tr[f"{t}_{pid}_x"], tr[f"{t}_{pid}_y"] = to_metres(df[f"{pid}_x"].astype(float),
                                                                  df[f"{pid}_y"].astype(float))
        cache.parent.mkdir(parents=True, exist_ok=True)
        tr.to_parquet(cache)
    return tr, _read_events_json(root / "Sample_Game_3_events.json", teams)
