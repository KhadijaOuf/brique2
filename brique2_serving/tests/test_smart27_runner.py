"""Tests unitaires pour `brique2_serving/smart27_runner.py` et les notebooks `smart27`."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from brique2_serving.smart27_runner import (
    charger_config_commune,
    construire_configs_smart27,
    fusionner_et_comparer_lots,
    generer_bilan_smart27_markdown,
    installer_patch_compat_gptqmodel_t4,
    selectionner_gagnant_par_experience,
)


def test_repartition_smart27_exacte() -> None:
    cfg = charger_config_commune()
    c_all = construire_configs_smart27("all", cfg)
    c_12 = construire_configs_smart27("exp1_exp2", cfg)
    c_34 = construire_configs_smart27("exp3_exp4", cfg)

    assert len(c_all) == 27
    assert len(c_12) == 19
    assert len(c_34) == 8
    assert {c["config_id"] for c in c_12}.isdisjoint({c["config_id"] for c in c_34})
    assert {c["config_id"] for c in c_12} | {c["config_id"] for c in c_34} == {c["config_id"] for c in c_all}
    assert all(c["sym"] is True for c in c_12)
    assert all(c["sym"] is False for c in c_34)


def test_selection_interne_et_fusion_markdown(tmp_path: Path) -> None:
    cfg = charger_config_commune()
    configs_mock_a = [
        {
            "exp_id": "E1",
            "config_id": "gptq_b4_da0_sym1_c128_gs128",
            "desc_act": False,
            "sym": True,
            "n_calibration": 128,
            "group_size": 128,
            "statut": "termine",
            "compatible_vllm": True,
            "compatible_marlin": True,
            "perplexite": 4.10,
            "delta_ppl_pct": 0.80,
            "taille_disque_go": 5.2,
            "temps_total_sec": 1140.0,
            "par_categorie": {"code": {"perplexite": 2.52, "delta_ppl_pct": 0.8}},
            "sanity_generation": {"ok": True},
        },
        {
            "exp_id": "E2",
            "config_id": "gptq_b4_da1_sym1_c192_gs64",
            "desc_act": True,
            "sym": True,
            "n_calibration": 192,
            "group_size": 64,
            "statut": "termine",
            "compatible_vllm": True,
            "compatible_marlin": True,
            "perplexite": 4.18,
            "delta_ppl_pct": 2.70,  # hors seuil > 2.0%
            "taille_disque_go": 5.4,
            "temps_total_sec": 1400.0,
            "sanity_generation": {"ok": True},
        },
    ]
    configs_mock_b = [
        {
            "exp_id": "E3",
            "config_id": "gptq_b4_da0_sym0_c192_gs128",
            "desc_act": False,
            "sym": False,
            "n_calibration": 192,
            "group_size": 128,
            "statut": "termine",
            "compatible_vllm": True,
            "compatible_marlin": False,
            "perplexite": 4.12,
            "delta_ppl_pct": 1.20,
            "taille_disque_go": 5.2,
            "temps_total_sec": 1300.0,
            "sanity_generation": {"ok": True},
        },
        {
            "exp_id": "E4",
            "config_id": "gptq_b4_da1_sym0_c192_gs32",
            "desc_act": True,
            "sym": False,
            "n_calibration": 192,
            "group_size": 32,
            "statut": "echec",
            "erreur": "OOM simule",
            "temps_total_sec": 50.0,
        },
    ]

    j1 = tmp_path / "resultats_exp1_exp2.json"
    j2 = tmp_path / "resultats_exp3_exp4.json"
    j1.write_text(
        json.dumps({"run_id": "r1", "model_in": "m", "seed": 42, "reference_fp16": {"perplexite": 4.07}, "configurations": configs_mock_a}),
        encoding="utf-8",
    )
    j2.write_text(
        json.dumps({"run_id": "r2", "model_in": "m", "seed": 42, "reference_fp16": {"perplexite": 4.07}, "configurations": configs_mock_b}),
        encoding="utf-8",
    )

    g = selectionner_gagnant_par_experience(configs_mock_a + configs_mock_b, cfg)
    assert g["E1"]["statut_selection"] == "admissible"
    assert g["E2"]["statut_selection"] == "hors_seuil_meilleur_repli"
    assert g["E3"]["statut_selection"] == "admissible"
    assert g["E4"]["statut_selection"] == "aucun_run_termine"

    md_path = tmp_path / "bilan_test.md"
    fusion = fusionner_et_comparer_lots(j1, j2, tmp_path / "fus.json", md_path, cfg)
    assert len(fusion["configurations"]) == 4
    assert fusion["alertes_integrite"] == []
    md_text = md_path.read_text(encoding="utf-8")
    assert "Gagnants internes retenus" in md_text
    assert "OOM simule" in md_text

    # Verifier aussi le generateur direct
    generer_bilan_smart27_markdown(fusion, tmp_path / "bilan2.md", config_commune=cfg)
    assert (tmp_path / "bilan2.md").exists()


def test_notebooks_smart27_ast_valide() -> None:
    racine = Path(__file__).resolve().parent.parent
    for name in ("kaggle_exp1_exp2_sym_true.ipynb", "kaggle_exp3_exp4_sym_false.ipynb"):
        nb = json.loads((racine / name).read_text(encoding="utf-8"))
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                src = "\n".join(l for l in "".join(cell["source"]).splitlines() if not l.lstrip().startswith("!"))
                ast.parse(src)


def test_installer_patch_compat_et_lot_invalide() -> None:
    """Verifie l'idempotence de installer_patch_compat_gptqmodel_t4() et le rejet d'un lot inconnu."""
    info = installer_patch_compat_gptqmodel_t4()
    assert {"gptqmodel_disponible", "calibration_config_actif", "force_fp16_pre_ampere", "patch_deja_actif"}.issubset(
        info.keys()
    )
    with pytest.raises(ValueError, match="Lot inconnu"):
        construire_configs_smart27(lot="lot_inexistant")
