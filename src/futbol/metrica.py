"""Metrica Sports örnek verisi (3 maç): indirme ve ortak şemaya okuma.

Şema: metre, köken sol alt köşe, saha 105 x 68. İzleme tablosunun dizini `frame`; sütunlar `period`, `time`,
`{H|A}_{id}_x`, `{H|A}_{id}_y`, `ball_x`, `ball_y`. Olaylar: `team` ("H"/"A"), `type`, `subtype`, `period`,
`start_frame`, `end_frame`, `from`, `to`, `x0, y0, x1, y1`.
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
        "from": raw["From"].fillna(""), "to": raw["To"].fillna(""),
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
    raise ValueError(f"Bilinmeyen maç: {n}")
