import json
from pathlib import Path

import pytest

from src.futbol.statsbomb import fetch_json, scope_seasons

FIX = Path(__file__).parent / "fixtures"


class FakeResponse:
    def __init__(self, status, payload=None):
        self.status_code = status
        self._payload = payload

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class FakeSession:
    def __init__(self, status, payload=None):
        self.status = status
        self.payload = payload
        self.calls = 0

    def get(self, url, timeout=None):
        self.calls += 1
        return FakeResponse(self.status, self.payload)


def test_scope_seasons_picks_male_360_in_order():
    comps = json.loads((FIX / "competitions_sample.json").read_text(encoding="utf-8"))
    assert scope_seasons(comps) == [(55, 43), (43, 106), (55, 282)]


def test_scope_seasons_raises_when_missing():
    with pytest.raises(ValueError):
        scope_seasons([])


def test_fetch_json_returns_none_on_404(tmp_path):
    session = FakeSession(status=404)
    assert fetch_json("three-sixty/1.json", root=tmp_path, session=session) is None
    assert not (tmp_path / "three-sixty/1.json").exists()


def test_fetch_json_uses_cache(tmp_path):
    p = tmp_path / "x.json"
    p.write_text("[1]", encoding="utf-8")
    session = FakeSession(status=500)
    assert fetch_json("x.json", root=tmp_path, session=session) == [1]
    assert session.calls == 0


def test_fetch_json_downloads_and_saves(tmp_path):
    session = FakeSession(status=200, payload={"a": 1})
    assert fetch_json("sub/y.json", root=tmp_path, session=session) == {"a": 1}
    assert json.loads((tmp_path / "sub/y.json").read_text(encoding="utf-8")) == {"a": 1}


@pytest.mark.network
def test_real_competitions_have_three_scope_seasons(tmp_path):
    comps = fetch_json("competitions.json", root=tmp_path)
    assert len(scope_seasons(comps)) == 3
