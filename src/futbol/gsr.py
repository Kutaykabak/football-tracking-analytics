"""SoccerNet-GSR (Hugging Face) zip'lerini HTTP Range ile okumak; etiketleri tabloya çevirmek; örnek kareleri çekmek.

Zip'lerin tamamı indirilmez: merkezi dizin, etiket dosyaları ve seçilen kareler parça parça okunur.
"""
from __future__ import annotations

import io
import json
import shutil
import threading
import time
import zipfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

RAW = Path("data/raw/gsr")
PROCESSED = Path("data/processed")
URL = "https://huggingface.co/datasets/SoccerNet/SN-GSR-2025/resolve/main/{split}.zip"
IMG_W, IMG_H, FPS = 1920, 1080, 25
SEQ_LEN = 750
STEP = {"train": 10, "valid": 10, "test": 5}
ROLES = {1: "player", 2: "goalkeeper", 3: "referee"}
PERSON_COLUMNS = ["clip", "frame", "track_id", "role", "team", "jersey", "x", "y", "w", "h",
                  "foot_u", "foot_v", "px", "py"]
LINE_COLUMNS = ["clip", "frame", "line", "u", "v"]


class RangeFile(io.RawIOBase):
    """Uzaktaki bir dosyayı `fetch(start, end_inclusive)` ile parça parça okuyan, aranabilir dosya."""

    def __init__(self, size: int, fetch: Callable[[int, int], bytes]):
        super().__init__()
        self.size, self._fetch, self.pos = size, fetch, 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        base = {0: 0, 1: self.pos, 2: self.size}[whence]
        self.pos = base + offset
        return self.pos

    def readinto(self, b) -> int:
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        data = self._fetch(self.pos, self.pos + n - 1)
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)


def _http_fetcher(url: str, retries: int = 3):
    import requests

    session = requests.Session()

    def fetch(start: int, end: int) -> bytes:
        for attempt in range(retries + 1):
            try:
                r = session.get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=120)
                r.raise_for_status()
                return r.content
            except Exception:
                if attempt == retries:
                    raise
                time.sleep(2 ** attempt)
        raise RuntimeError("ulaşılamaz")

    return fetch


def open_remote_zip(split: str) -> zipfile.ZipFile:
    import requests

    head = requests.head(URL.format(split=split), allow_redirects=True, timeout=60)
    head.raise_for_status()
    raw = RangeFile(int(head.headers["content-length"]), _http_fetcher(head.url))
    return zipfile.ZipFile(io.BufferedReader(raw, buffer_size=1 << 20))


def parse_labels(d: dict, clip: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Bir klibin Labels-GameState.json'u → (kişiler, saha çizgisi noktaları). Top ve 'other' dışarıda."""
    frame_of = {im["image_id"]: int(Path(im["file_name"]).stem) for im in d["images"]}
    persons, lines = [], []
    for a in d["annotations"]:
        frame = frame_of.get(a["image_id"])
        if frame is None:
            continue
        cat = a.get("category_id")
        if cat in ROLES:
            b, p = a["bbox_image"], a.get("bbox_pitch") or {}
            persons.append({
                "clip": clip, "frame": frame, "track_id": int(a.get("track_id", -1)), "role": ROLES[cat],
                "team": a["attributes"].get("team"), "jersey": a["attributes"].get("jersey"),
                "x": float(b["x"]), "y": float(b["y"]), "w": float(b["w"]), "h": float(b["h"]),
                "foot_u": float(b["x"]) + float(b["w"]) / 2, "foot_v": float(b["y"]) + float(b["h"]),
                "px": float(p.get("x_bottom_middle", "nan")), "py": float(p.get("y_bottom_middle", "nan")),
            })
        elif a.get("supercategory") == "pitch":
            for name, pts in a.get("lines", {}).items():
                for q in pts:
                    lines.append({"clip": clip, "frame": frame, "line": name,
                                  "u": float(q["x"]) * IMG_W, "v": float(q["y"]) * IMG_H})
    return pd.DataFrame(persons, columns=PERSON_COLUMNS), pd.DataFrame(lines, columns=LINE_COLUMNS)


def sample_frames(split: str) -> list[int]:
    return list(range(1, SEQ_LEN + 1, STEP[split]))


def fetch_member(z: zipfile.ZipFile, name: str, dest: Path) -> None:
    """Zip üyesini `dest`'e yazar: önce `.part`, bitince yeniden adlandırma. `dest` varsa hiçbir şey okumaz."""
    dest = Path(dest)
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(".part")
    with z.open(name) as src, open(part, "wb") as out:
        shutil.copyfileobj(src, out, length=1 << 20)
    part.replace(dest)


def download(split: str, workers: int = 8) -> dict:
    """Etiketler → parquet; örnek kareler → data/raw/gsr/{split}/{clip}/{frame:06d}.jpg. Var olanlar atlanır."""
    z = open_remote_zip(split)
    label_names = sorted(n for n in z.namelist() if n.endswith("Labels-GameState.json"))
    clips = [n.split("/")[0] for n in label_names]
    p_path, l_path = PROCESSED / f"gsr_{split}_persons.parquet", PROCESSED / f"gsr_{split}_lines.parquet"
    label_mb = 0.0
    if not (p_path.exists() and l_path.exists()):
        P, L = [], []
        for name, clip in zip(label_names, clips):
            label_mb += z.getinfo(name).compress_size / 1e6
            persons, lines = parse_labels(json.loads(z.read(name)), clip)
            P.append(persons)
            L.append(lines)
        PROCESSED.mkdir(parents=True, exist_ok=True)
        pd.concat(P, ignore_index=True).to_parquet(p_path, index=False)
        pd.concat(L, ignore_index=True).to_parquet(l_path, index=False)

    members = set(z.namelist())
    jobs = [(f"{clip}/img1/{f:06d}.jpg", RAW / split / clip / f"{f:06d}.jpg")
            for clip in clips for f in sample_frames(split)]
    jobs = [(m, d) for m, d in jobs if m in members and not d.exists()]
    image_mb = sum(z.getinfo(m).compress_size for m, _ in jobs) / 1e6
    local = threading.local()

    def work(job):
        if not hasattr(local, "z"):
            local.z = open_remote_zip(split)
        fetch_member(local.z, *job)

    with ThreadPoolExecutor(workers) as ex:
        for i, _ in enumerate(ex.map(work, jobs), 1):
            if i % 500 == 0:
                print(f"  {split}: {i}/{len(jobs)} kare", flush=True)
    persons = pd.read_parquet(p_path)
    return {"split": split, "clips": len(clips), "frames_labelled": int(persons.groupby("clip").frame.nunique().sum()),
            "persons": len(persons), "label_mb": round(label_mb, 1), "new_images": len(jobs),
            "image_mb": round(image_mb, 1)}
