"""Tests de configuration et syntaxe des notebooks."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent.parent


def test_fichiers_config_et_notebooks_valides() -> None:
    """Verifie les valeurs essentielles de configuration et le format des notebooks cibles."""
    cfg = json.loads((ROOT_DIR / "brique2_serving" / "config_brique2.json").read_text(encoding="utf-8"))
    assert cfg["calibration"]["tailles_a_tester"] == [128, 192, 256]
    assert -1 in cfg["gptq"]["group_sizes_a_tester"]
    assert 128 in cfg["gptq"]["group_sizes_a_tester"]

    for nb_name in ("launch_vllm.ipynb", "launch_vllm_kaggle.ipynb", "kaggle_gptq_experiments.ipynb"):
        nb_path = ROOT_DIR / "brique2_serving" / nb_name
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4
        assert len(nb["cells"]) >= 5


def test_config_brique2_et_syntaxe_notebook_experiments() -> None:
    """Verifie les chemins de configuration des corpus et la syntaxe Python des cellules du notebook."""
    cfg = json.loads((ROOT_DIR / "brique2_serving" / "config_brique2.json").read_text(encoding="utf-8"))
    assert cfg["calibration"]["splits_figes_dir"] == "brique2_serving/calibration_datasets_gptq"
    assert cfg["calibration"]["mode_eval_separe"] is True
    assert sum(cfg["calibration"]["poids_categories"].values()) == pytest.approx(1.0)
    assert cfg["perplexite"]["eval_corpus_path"] == "brique2_serving/eval_datasets_gptq/validation_ppl.json"
    assert cfg["perplexite"]["test_corpus_path"] == "brique2_serving/eval_datasets_gptq/test_ppl.json"

    nb_path = ROOT_DIR / "brique2_serving" / "kaggle_gptq_experiments.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            code_sans_magics = "\n".join(
                ligne for ligne in "".join(cell["source"]).splitlines() if not ligne.lstrip().startswith("!")
            )
            ast.parse(code_sans_magics)
