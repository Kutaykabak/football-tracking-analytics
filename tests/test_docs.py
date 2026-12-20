"""Okuyucuya giden metinlerin gerçek ayarlarla tutarlılığı."""
import sys
from pathlib import Path

from src.futbol.plots import LABELS

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from notebook_cells import CELLS  # noqa: E402

MD = " ".join(" ".join(b["tr"].split() + b["en"].split()) for k, b in CELLS if k == "md")


def test_notebook_states_actual_sampler_settings():
    assert "2 zincir" not in MD and "2 chains" not in MD
    assert "4 zincir" in MD and "4 chains" in MD


def test_end_y_abs_label_is_not_halfway_line():
    assert "orta çizgi" not in LABELS["tr"]["features"]["end_y_abs"]
    assert "centre line" not in LABELS["en"]["features"]["end_y_abs"]


def test_limitations_mention_boundary_passes():
    assert "taç" in MD or "kenar çizgisi" in MD
    assert "touchline" in MD


def test_sensitivity_not_described_as_nested():
    assert "adding length and direction" not in MD


def test_requirements_list_sampler_and_kernel():
    req = (ROOT / "requirements.txt").read_text(encoding="utf-8").split()
    assert "nutpie" in req and "ipykernel" in req


def test_part2_states_horizon_and_censoring():
    from notebook_cells_part2 import CELLS_PART2
    md = " ".join(" ".join(b["tr"].split() + b["en"].split()) for k, b in CELLS_PART2 if k == "md").lower()
    assert "20 sn" in md and "20 s" in md
    assert "sansür" in md and "censor" in md
