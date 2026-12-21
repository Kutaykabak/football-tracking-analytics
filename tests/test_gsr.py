import io
import json
import zipfile
from pathlib import Path

import pytest

from src.futbol.gsr import RangeFile, fetch_member, parse_labels, sample_frames

FIX = Path(__file__).parent / "fixtures"


def _zip_bytes(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in members.items():
            z.writestr(name, data)
    return buf.getvalue()


def _open(b: bytes, calls: list | None = None, fail_after: int | None = None) -> zipfile.ZipFile:
    def fetch(start: int, end: int) -> bytes:
        if calls is not None:
            calls.append((start, end))
            if fail_after is not None and len(calls) > fail_after:
                raise ConnectionError("kesildi")
        return b[start:end + 1]

    return zipfile.ZipFile(io.BufferedReader(RangeFile(len(b), fetch), buffer_size=64))


@pytest.fixture
def labels():
    return parse_labels(json.load(open(FIX / "gsr_labels.json", encoding="utf-8")), "SNGS-999")


def test_range_file_reads_zip():
    b = _zip_bytes({"a/x.txt": b"merhaba" * 50, "a/y.bin": bytes(range(256)) * 4})
    calls: list = []
    z = _open(b, calls)
    assert z.read("a/x.txt") == b"merhaba" * 50
    assert z.read("a/y.bin") == bytes(range(256)) * 4
    assert len(calls) > 0


def test_parse_labels_persons(labels):
    persons, _ = labels
    assert len(persons) == 6
    assert set(persons.role) == {"player", "goalkeeper", "referee"}
    assert list(persons.columns) == ["clip", "frame", "track_id", "role", "team", "jersey", "x", "y", "w", "h",
                                     "foot_u", "foot_v", "px", "py"]
    assert (persons.foot_v == persons.y + persons.h).all()
    assert (persons.foot_u == persons.x + persons.w / 2).all()
    p = persons[(persons.frame == 1) & (persons.role == "player")].iloc[0]
    assert p.px == pytest.approx(-9.0) and p.py == pytest.approx(5.0) and p.team == "left"
    assert sorted(persons.frame.unique()) == [1, 2]


def test_parse_labels_lines_in_pixels(labels):
    _, lines = labels
    assert len(lines) == 2 * 5
    first = lines[(lines.frame == 1) & (lines.line == "Side line top")].iloc[1]
    assert first.u == pytest.approx(0.25 * 1920) and first.v == pytest.approx(0.35 * 1080)


def test_sample_frames():
    assert sample_frames("test")[:3] == [1, 6, 11]
    assert len(sample_frames("valid")) == 75
    assert len(sample_frames("test")) == 150
    assert max(sample_frames("train")) <= 750


def test_fetch_member_atomic(tmp_path):
    payload = bytes(range(256)) * 40
    b = _zip_bytes({"SNGS-1/img1/000001.jpg": payload})
    dest = tmp_path / "000001.jpg"

    bad = _open(b)
    bad.fp.raw._fetch = _failing(bad.fp.raw._fetch, after=1)
    with pytest.raises(ConnectionError):
        fetch_member(bad, "SNGS-1/img1/000001.jpg", dest)
    assert not dest.exists()

    calls: list = []
    good = _open(b, calls)
    fetch_member(good, "SNGS-1/img1/000001.jpg", dest)
    assert dest.read_bytes() == payload
    assert not dest.with_suffix(".part").exists()
    n = len(calls)
    fetch_member(good, "SNGS-1/img1/000001.jpg", dest)
    assert len(calls) == n


def _failing(fetch, after: int):
    count = {"n": 0}

    def wrapped(s, e):
        count["n"] += 1
        if count["n"] > after:
            raise ConnectionError("kesildi")
        return fetch(s, e)

    return wrapped


def test_parse_labels_missing_pitch_position():
    d = json.load(open(FIX / "gsr_labels.json", encoding="utf-8"))
    d["annotations"][0]["bbox_pitch"] = None
    persons, _ = parse_labels(d, "SNGS-999")
    assert len(persons) == 6
    assert persons.px.isna().sum() == 1 and persons.py.isna().sum() == 1
