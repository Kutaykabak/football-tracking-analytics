"""Türkçe ve İngilizce not defterlerini tek hücre listesinden üretir ve çalıştırır.

Kullanım: py tools/make_notebooks.py  (proje kökünden)
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = {"tr": ROOT / "notebooks" / "futbol_analizi.ipynb", "en": ROOT / "notebooks" / "football_analysis.ipynb"}

sys.path.insert(0, str(Path(__file__).parent))
from notebook_cells import CELLS  # noqa: E402
from notebook_cells_part2 import CELLS_PART2  # noqa: E402
from notebook_cells_part3 import CELLS_PART3  # noqa: E402
from notebook_cells_part4 import CELLS_PART4  # noqa: E402


def build(lang: str) -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    cells = [nbf.v4.new_code_cell(f'LANG = "{lang}"')]
    for kind, body in CELLS + CELLS_PART2 + CELLS_PART3 + CELLS_PART4:
        if kind == "md":
            cells.append(nbf.v4.new_markdown_cell(body[lang].strip()))
        else:
            cells.append(nbf.v4.new_code_cell(body.strip()))
    nb.cells = cells
    return nb


def main() -> None:
    for lang, path in OUT.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        nbf.write(build(lang), path)
        subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute",
                        "--inplace", "--ExecutePreprocessor.timeout=1800", str(path)], check=True)
        print("yazıldı:", path)


if __name__ == "__main__":
    main()
