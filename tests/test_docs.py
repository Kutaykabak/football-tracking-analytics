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


def _part2_md():
    from notebook_cells_part2 import CELLS_PART2
    return " ".join(" ".join(b["tr"].split() + b["en"].split()) for k, b in CELLS_PART2 if k == "md").lower()


def test_part2_definition_mentions_fouls_and_set_piece_to_loser():
    md = _part2_md()
    assert "faul" in md and "foul" in md
    assert "kaybeden takıma" in md and "awarded to the losing team" in md


def test_part2_crude_share_vs_kaplan_meier():
    md = _part2_md()
    assert "ham" in md and "crude" in md and "%60" in md and "60%" in md


def test_part2_has_sensitivity_cell():
    from notebook_cells_part2 import CELLS_PART2
    assert any(k == "code" and "press_teams_sens" in b for k, b in CELLS_PART2)


def test_readme_part2_ranking_caveat():
    en = (ROOT / "README.md").read_text(encoding="utf-8")
    tr = (ROOT / "README.tr.md").read_text(encoding="utf-8")
    assert "overlap" in en.split("## Part 2")[1].split("## Run it")[0]
    assert "iç içe" in tr.split("## Bölüm 2")[1].split("## Çalıştırma")[0]


def _md3() -> str:
    from notebook_cells_part3 import CELLS_PART3
    return " ".join(" ".join(b["tr"].split() + b["en"].split()) for k, b in CELLS_PART3 if k == "md")


def test_part3_states_model_constants():
    md = _md3()
    for tr_, en_ in (("0,7 s", "0.7 s"), ("5 m/s", "5 m/s"), ("0,45", "0.45"), ("4,3", "4.3"), ("15 m/s", "15 m/s")):
        assert tr_ in md and en_ in md


def test_part3_states_velocity_limit():
    md = _md3()
    assert "Sınırlar" in md and "Limitations" in md
    assert "hızsız" in md.lower() and "without velocit" in md.lower()


def test_readme_part3_section():
    for name, head in (("README.md", "Part 3"), ("README.tr.md", "Bölüm 3")):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert head in text and "Metrica" in text


def _part4_source() -> str:
    return (ROOT / "tools" / "notebook_cells_part4.py").read_text(encoding="utf-8")


def _md4() -> str:
    from notebook_cells_part4 import CELLS_PART4
    return " ".join(" ".join(b["tr"].split() + b["en"].split()) for k, b in CELLS_PART4 if k == "md")


def test_part4_no_images():
    src = _part4_source()
    for banned in ("imread", "Image.open", "img1", "data/raw/gsr"):
        assert banned not in src, banned


def test_part4_states_limits():
    md = _md4()
    assert "Sınırlar" in md and "Limitations" in md
    assert "yanlış pozitif" in md.lower() and "false positive" in md.lower()
    assert "GSR" in md
    for name, head in (("README.md", "Part 4"), ("README.tr.md", "Bölüm 4")):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert head in text and "SoccerNet" in text
