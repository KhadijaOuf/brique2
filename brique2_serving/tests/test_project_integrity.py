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
    assert len(code_cells) >= 9  # v1: 9 cellules code ; v2 (+cellule diagnostic pass@k): 10 cellules code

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


def test_notebook_arbitrage_vllm_final_ast_et_coherence() -> None:
    """Verifie le notebook Colab d'arbitrage final vLLM L4 (nbformat=4, AST Python, Marlin & bruit cours)."""
    nb_path = ROOT_DIR / "brique2_serving" / "colab_arbitrage_vllm_E1_vs_E3.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 6

    sources = []
    for cell in code_cells:
        src = "".join(cell["source"])
        cleaned = "\n".join(
            "pass" if ligne.lstrip().startswith(("!", "%")) else ligne
            for ligne in src.splitlines()
        )
        ast.parse(cleaned)
        sources.append(src)

    full_code = "\n".join(sources)
    assert "E1_gptq_marlin_vllm_ready" in full_code
    assert "gptq_marlin" in full_code
    assert "--model-impl" in full_code
    assert "comparer_bruit_cours" in full_code


def test_coherence_config_finale_client_et_resultats_l4() -> None:
    """Verifie la coherence exacte entre config_brique2.json, client_vllm, launch_vllm et les resultats L4."""
    from brique2_serving.client_vllm import DEFAULT_MODEL_NAME

    b2_dir = ROOT_DIR / "brique2_serving"
    cfg = json.loads((b2_dir / "config_brique2.json").read_text(encoding="utf-8"))
    assert cfg["modele"]["statut_adoption"] == "ADOPTE"
    assert cfg["modele"]["config_adoptee"] == "E1_gptq_b4_da0_sym1_c192_gs32"
    assert cfg["modele"]["use_lora"] is True
    assert cfg["gptq"]["group_size_defaut"] == 32
    assert cfg["calibration"]["taille_defaut"] == 192
    assert cfg["vllm"]["quantization"] == "gptq_marlin"
    assert cfg["vllm"]["model_impl"] == "vllm"
    assert cfg["vllm"]["served_model_name"] == DEFAULT_MODEL_NAME

    res_dir = b2_dir / "resultats_finaux_brique2"
    r4_path = res_dir / "quantification_4configs" / "resultats_finale_4configs.json"
    ra_path = res_dir / "arbitrage_vllm_final" / "resultats_arbitrage_vllm.json"
    assert r4_path.is_file()
    assert ra_path.is_file()
    assert (res_dir / "quantification_4configs" / "rapport_final_moteur_darija.md").is_file()
    assert (res_dir / "arbitrage_vllm_final" / "rapport_arbitrage_vllm_E1_vs_E3.md").is_file()
    assert len(list((res_dir / "quantification_4configs" / "graphs").glob("*.png"))) == 4
    assert len(list((res_dir / "arbitrage_vllm_final" / "graphs").glob("*.png"))) == 4
    assert (ROOT_DIR / "rapport_final_complet_brique2_iliacode.pdf").is_file()

    ra = json.loads(ra_path.read_text(encoding="utf-8"))
    gt = next(m for m in ra["modeles"] if m["id"] == "GT_16bits")
    e1 = next(m for m in ra["modeles"] if m["id"] == "E1_marlin")
    e3 = next(m for m in ra["modeles"] if m["id"] == "E3_asym")
    assert gt["statut"] == "termine"
    assert e1["statut"] == "termine"
    assert e3["statut"] == "incompatible_vllm"

    mes = cfg["vllm"]["mesures_reelles_l4"]
    assert mes["marlin_layers"] == e1["vllm_logs_reels"]["marlin_layers_count"]
    assert mes["kv_cache_tokens"] == e1["vllm_logs_reels"]["kv_cache_tokens_reel"]
    assert mes["b30_debit_total_tok_s"] == pytest.approx(e1["bench_b30"]["debit_total_tokens_s"])
    assert mes["b30_latence_p95_sec"] == pytest.approx(e1["bench_b30"]["latence_p95_sec"])
    assert mes["pass1_avec_lora_pct"] == pytest.approx(e1["pass1_avec_lora"]["global"]["taux_pct"])
    assert mes["pass5_avec_lora_pct"] == pytest.approx(e1["pass5_avec_lora"]["pass_at_5_moy_pct"])

    choix_txt = (b2_dir / "choix_moteur.md").read_text(encoding="utf-8")
    assert "[À compléter" not in choix_txt
    assert "ADOPTÉ" in choix_txt
    assert "+1,77 %" in choix_txt
    assert "8,2695" in choix_txt

    lv_txt = (b2_dir / "launch_vllm.ipynb").read_text(encoding="utf-8")
    assert "gptq_marlin" in lv_txt
    assert "--model-impl" in lv_txt
    assert "E1_gptq_marlin_vllm_ready" in lv_txt

