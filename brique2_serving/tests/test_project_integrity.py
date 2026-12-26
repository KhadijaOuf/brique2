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


def test_notebook_colab_final_valide_et_sauvegarde_drive() -> None:
    """Verifie le notebook Colab final (JSON, AST, 4 configs retenues, hook B1, sauvegarde Drive)."""
    nb_path = ROOT_DIR / "brique2_serving" / "colab_quantification_finale_moteur_darija.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 9

    sources = []
    for cell in code_cells:
        src = "".join(cell["source"])
        ast.parse(src)
        sources.append(src)

    full_code = "\n".join(sources)
    for cid in (
        "gptq_b4_da0_sym1_c192_gs32",
        "gptq_b4_da1_sym1_c192_gs32",
        "gptq_b4_da0_sym0_c192_gs64",
        "gptq_b4_da1_sym0_c192_gs32",
    ):
        assert cid in full_code
    assert "verifier_sha256=True" in full_code
    assert "DRIVE_SAVE_DIR" in full_code
    assert "manifest_sauvegarde_drive.json" in full_code
    assert "os.sync()" in full_code


def test_brique1_integration_reglages_preprocess_et_eval_manifest() -> None:
    """Verifie la coherence des livrables Brique 1 (si implantes) et du manifeste d'evaluation B2."""
    reglages_path = ROOT_DIR / "brique1_nlp" / "reglages.json"
    if reglages_path.exists():
        contenu = reglages_path.read_text(encoding="utf-8").strip()
        if contenu.startswith("{"):
            reglages = json.loads(contenu)
            if "_todo" not in reglages:
                assert set(reglages.keys()) == {"fonction", "tests", "explication", "agent_outil"}
                for profil, vals in reglages.items():
                    assert 0.0 <= float(vals["temperature"]) <= 1.5, f"temperature invalide pour {profil}"
                    assert 0.0 < float(vals["top_p"]) <= 1.0, f"top_p invalide pour {profil}"
                    assert int(vals["max_tokens"]) >= 64, f"max_tokens invalide pour {profil}"

    try:
        from brique1_nlp.preprocess import preprocess as b1_preprocess
    except ImportError:
        b1_preprocess = None

    if b1_preprocess is not None:
        res = b1_preprocess("3afak chre7 liya had l fonction f validation.py")
        assert isinstance(res, dict)
        assert {"texte_propre", "texte_canonicalise", "fertilite_estimee"}.issubset(res.keys())
        assert "validation.py" in res["texte_canonicalise"]

    eval_manifest = json.loads(
        (ROOT_DIR / "brique2_serving" / "eval_datasets_gptq" / "eval_splits_manifest.json").read_text(encoding="utf-8")
    )
    assert eval_manifest
