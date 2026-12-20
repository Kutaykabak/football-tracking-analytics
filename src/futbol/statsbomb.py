"""StatsBomb açık verisini indirir ve diskte önbellekler."""
from __future__ import annotations

import json
from pathlib import Path

import requests

BASE_URL = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
RAW_DIR = Path("data/raw/statsbomb")
SCOPE: list[tuple[str, str]] = [
    ("UEFA Euro", "2020"),
    ("FIFA World Cup", "2022"),
    ("UEFA Euro", "2024"),
]


def fetch_json(rel_path: str, root: Path = RAW_DIR, session=None):
    """Dosya diskte varsa onu okur; yoksa indirip kaydeder. HTTP 404 -> None (kaydedilmez)."""
    path = Path(root) / rel_path
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    session = session or requests.Session()
    resp = session.get(f"{BASE_URL}/{rel_path}", timeout=30)
    if resp.status_code == 404:
        return None
    resp.raise_for_status()
    data = resp.json()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return data


def scope_seasons(competitions: list[dict]) -> list[tuple[int, int]]:
    """SCOPE sırasıyla (competition_id, season_id); yalnız erkek ve 360'lı sezonlar."""
    out = []
    for name, season in SCOPE:
        hits = [
            (c["competition_id"], c["season_id"])
            for c in competitions
            if c.get("competition_name") == name
            and str(c.get("season_name")) == season
            and c.get("competition_gender") == "male"
            and c.get("match_available_360")
        ]
        if not hits:
            raise ValueError(f"Kapsamdaki sezon bulunamadı: {name} {season}")
        out.append(hits[0])
    return out


def match_ids(root: Path = RAW_DIR) -> list[int]:
    comps = fetch_json("competitions.json", root=root)
    ids: list[int] = []
    for comp_id, season_id in scope_seasons(comps):
        matches = fetch_json(f"matches/{comp_id}/{season_id}.json", root=root)
        ids.extend(m["match_id"] for m in matches)
    return ids


def load_events(match_id: int, root: Path = RAW_DIR) -> list[dict]:
    return fetch_json(f"events/{match_id}.json", root=root)


def load_frames(match_id: int, root: Path = RAW_DIR) -> list[dict] | None:
    return fetch_json(f"three-sixty/{match_id}.json", root=root)
