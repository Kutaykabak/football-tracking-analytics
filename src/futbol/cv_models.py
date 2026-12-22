"""YOLO veri setleri, eğitim ve çıkarım. `ultralytics` yalnız fonksiyon içinde içe aktarılır (yalnız .venv-cv'de kurulu)."""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from src.futbol.gsr import IMG_H, IMG_W, PROCESSED, RAW
from src.futbol.pitch_model import KEYPOINTS, keypoints_from_lines

DET_CLASSES = ["player", "goalkeeper", "referee"]
YOLO_ROOT = PROCESSED / "yolo"
WEIGHTS = Path("models/cv")
SEED = 2026


def _mirror(name: str) -> str:
    return name.replace("left", "§").replace("right", "left").replace("§", "right")


_NAMES = [k[0] for k in KEYPOINTS]
FLIP_IDX = [_NAMES.index(_mirror(n)) for n in _NAMES]


def det_label_lines(persons_frame: pd.DataFrame) -> list[str]:
    """`cls cx cy w h` (0–1); kutu görüntüye kırpılır; yalnız oyuncu, kaleci, hakem."""
    out = []
    for r in persons_frame.itertuples(index=False):
        if r.role not in DET_CLASSES:
            continue
        x0, y0 = max(0.0, r.x), max(0.0, r.y)
        x1, y1 = min(float(IMG_W), r.x + r.w), min(float(IMG_H), r.y + r.h)
        if x1 <= x0 or y1 <= y0:
            continue
        cx, cy = (x0 + x1) / 2 / IMG_W, (y0 + y1) / 2 / IMG_H
        out.append(f"{DET_CLASSES.index(r.role)} {cx:.8g} {cy:.8g} {(x1 - x0) / IMG_W:.8g} {(y1 - y0) / IMG_H:.8g}")
    return out


def kp_label_line(kp: np.ndarray) -> str:
    """Tek nesne (tüm kare) + 24 nokta: görünen `u/W v/H 2`, görünmeyen `0 0 0`."""
    parts = ["0", "0.5", "0.5", "1", "1"]
    for u, v, vis in kp:
        parts += [f"{u / IMG_W:.8g}", f"{v / IMG_H:.8g}", "2"] if vis else ["0", "0", "0"]
    return " ".join(parts)


def _link(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def export_yolo(split: str, kind: str, root: Path = YOLO_ROOT) -> Path:
    """data/raw/gsr/{split} kareleri → root/{kind}/images|labels/{split}; `data_{kind}.yaml` yazılır."""
    base = root / kind
    persons = pd.read_parquet(PROCESSED / f"gsr_{split}_persons.parquet")
    lines = pd.read_parquet(PROCESSED / f"gsr_{split}_lines.parquet") if kind == "kp" else None
    by_p = dict(tuple(persons.groupby(["clip", "frame"])))
    by_l = dict(tuple(lines.groupby(["clip", "frame"]))) if lines is not None else {}
    n = 0
    for img in sorted((RAW / split).glob("*/*.jpg")):
        clip, frame = img.parent.name, int(img.stem)
        stem = f"{clip}_{frame:06d}"
        _link(img, base / "images" / split / f"{stem}.jpg")
        lab = base / "labels" / split / f"{stem}.txt"
        lab.parent.mkdir(parents=True, exist_ok=True)
        if kind == "det":
            rows = det_label_lines(by_p.get((clip, frame), persons.iloc[:0]))
        else:
            g = by_l.get((clip, frame))
            kp = keypoints_from_lines(g) if g is not None else np.zeros((len(KEYPOINTS), 3))
            rows = [kp_label_line(kp)] if kp[:, 2].any() else []
        lab.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
        n += 1
    if split == "valid":  # her epoch'taki doğrulama için karelerin üçte biri (tam valid seçimlerde kullanılıyor)
        sub = sorted((base / "images" / "valid").glob("*.jpg"))[::3]
        (base / "valid_sub.txt").write_text("\n".join(x.resolve().as_posix() for x in sub) + "\n", encoding="utf-8")
    yaml = [f"path: {base.resolve().as_posix()}", "train: images/train", "val: valid_sub.txt"]
    if kind == "det":
        yaml += ["names:"] + [f"  {i}: {c}" for i, c in enumerate(DET_CLASSES)]
    else:
        yaml += ["names:", "  0: pitch", f"kpt_shape: [{len(KEYPOINTS)}, 3]", f"flip_idx: {FLIP_IDX}"]
    (root / f"data_{kind}.yaml").write_text("\n".join(yaml) + "\n", encoding="utf-8")
    print(f"{kind}/{split}: {n} kare", flush=True)
    return root / f"data_{kind}.yaml"


def _train(task: str, data: Path, model: str, epochs: int, imgsz: int, name: str, batch: int, patience: int) -> Path:
    from ultralytics import YOLO

    for size in [s for s in (1280, 960, 640) if s <= imgsz]:
        try:
            last = next(Path("runs").rglob(f"{name}_{size}/weights/last.pt"), None)
            if last is not None and not (WEIGHTS / f"{name}.pt").exists():
                # Yarıda kalmış eğitim (bilgisayar kapandı vb.): son kayıt noktasından aynı ayarlarla devam
                print(f"{name}: {last} kaydından devam ediliyor", flush=True)
                res = YOLO(str(last)).train(resume=True)
            else:
                res = YOLO(model).train(data=str(data), epochs=epochs, imgsz=size, batch=batch, patience=patience,
                                        seed=SEED, project="runs", name=f"{name}_{size}", exist_ok=True, workers=2,
                                        plots=False)
            best = Path(res.save_dir) / "weights" / "best.pt"
            WEIGHTS.mkdir(parents=True, exist_ok=True)
            shutil.copy2(best, WEIGHTS / f"{name}.pt")
            print(f"{name}: imgsz {size}, en iyi ağırlık {best}", flush=True)
            return WEIGHTS / f"{name}.pt"
        except RuntimeError as e:  # CUDA bellek yetmezliği → bir kademe küçük görüntü
            print(f"{name}: hata: {str(e)[:400]}", flush=True)
            if "out of memory" not in str(e).lower() or last is not None:
                raise  # yarıda kalan çalıştırmada küçültmek sıfırdan başlamak demek: önce yeniden dene
            print(f"{name}: imgsz {size} belleğe sığmadı, küçültülüyor", flush=True)
    raise RuntimeError(f"{name}: hiçbir boyut belleğe sığmadı")


def train_detector(epochs: int = 25, imgsz: int = 960, model: str = "yolo11n.pt", batch: int = 4,
                   patience: int = 8) -> Path:
    return _train("detect", YOLO_ROOT / "data_det.yaml", model, epochs, imgsz, "det", batch, patience)


def train_keypoints(epochs: int = 40, imgsz: int = 640, model: str = "yolo11n-pose.pt", batch: int = 8,
                    patience: int = 10) -> Path:
    return _train("pose", YOLO_ROOT / "data_kp.yaml", model, epochs, imgsz, "kp", batch, patience)


def boxes_to_rows(clip: str, frame: int, xyxy, cls, conf, track_id=None) -> pd.DataFrame:
    xyxy = np.asarray(xyxy, float).reshape(-1, 4)
    tid = np.full(len(xyxy), -1) if track_id is None else np.asarray(track_id, int)
    return pd.DataFrame({
        "clip": clip, "frame": frame, "x": xyxy[:, 0], "y": xyxy[:, 1], "w": xyxy[:, 2] - xyxy[:, 0],
        "h": xyxy[:, 3] - xyxy[:, 1], "cls": np.asarray(cls, int), "conf": np.asarray(conf, float), "track_id": tid,
        "foot_u": (xyxy[:, 0] + xyxy[:, 2]) / 2, "foot_v": xyxy[:, 3],
    })


def _clip_images(split: str) -> dict[str, list[Path]]:
    return {d.name: sorted(d.glob("*.jpg")) for d in sorted((RAW / split).iterdir()) if d.is_dir()}


def _imgsz(weights, default: int) -> int:
    from ultralytics import YOLO

    try:
        return int(YOLO(str(weights)).ckpt.get("train_args", {}).get("imgsz", default))
    except Exception:
        return default


def run_detections(split: str, name: str, weights, classes=None, tracker: bool = False, imgsz: int = 1280) -> Path:
    """Klip klip, kare sırasıyla tespit (güven ≥ 0,05); `tracker` ise ByteTrack (varsayılan ayarlar) ile iz kimliği.
    COCO modelinde yalnız `person` (sınıf 0) alınır ve oyuncu sayılır."""
    from ultralytics import YOLO

    out = []
    for clip, paths in _clip_images(split).items():
        model = YOLO(str(weights))  # her klipte yeni model: izleyici sıfırlanır
        for path in paths:
            kw = dict(conf=0.05, imgsz=imgsz, verbose=False, classes=classes)
            r = (model.track(str(path), persist=True, tracker="bytetrack.yaml", **kw) if tracker
                 else model.predict(str(path), **kw))[0]
            b = r.boxes
            tid = b.id.cpu().numpy() if tracker and b.id is not None else None
            out.append(boxes_to_rows(clip, int(path.stem), b.xyxy.cpu().numpy(), b.cls.cpu().numpy(),
                                     b.conf.cpu().numpy(), tid))
    df = pd.concat(out, ignore_index=True)
    dest = PROCESSED / f"cv_{split}_{name}_dets.parquet"
    df.to_parquet(dest, index=False)
    print(f"{split}/{name}: {len(df)} tespit, {sum(len(p) for p in _clip_images(split).values())} kare", flush=True)
    return dest


def run_keypoints(split: str, weights, imgsz: int = 960) -> Path:
    """Her karede en güvenilir 'pitch' örneğinin 24 noktası (`clip, frame, k, u, v, conf`); örnek yoksa güven 0."""
    from ultralytics import YOLO

    model, rows = YOLO(str(weights)), []
    for clip, paths in _clip_images(split).items():
        for path in paths:
            r = model.predict(str(path), conf=0.05, imgsz=imgsz, verbose=False)[0]
            xy, cf = np.zeros((len(KEYPOINTS), 2)), np.zeros(len(KEYPOINTS))
            if r.keypoints is not None and len(r.boxes):
                best = int(r.boxes.conf.cpu().numpy().argmax())
                xy = r.keypoints.xy.cpu().numpy()[best]
                cf = r.keypoints.conf.cpu().numpy()[best] if r.keypoints.conf is not None else np.ones(len(xy))
            rows += [{"clip": clip, "frame": int(path.stem), "k": k, "u": float(xy[k, 0]), "v": float(xy[k, 1]),
                      "conf": float(cf[k])} for k in range(len(KEYPOINTS))]
    df = pd.DataFrame(rows)
    dest = PROCESSED / f"cv_{split}_kp.parquet"
    df.to_parquet(dest, index=False)
    print(f"{split}/kp: {df[['clip', 'frame']].drop_duplicates().shape[0]} kare", flush=True)
    return dest
