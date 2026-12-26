"""Tests unitaires pytest (sans GPU) pour `brique2_serving/smoke_test_gptq.py`
et le notebook `brique2_serving/kaggle_gptq_smoke_test.ipynb`."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any, Dict

import pytest

from brique2_serving.smoke_test_gptq import (
    calculer_projections_kaggle,
    charger_etat_experiences,
    empreinte_parametres_config,
    identifiant_config,
    mesurer_disque_libre_go,
    construire_grille_configs,
    executer_grille_incrementale,
    generer_rapport_smoke_markdown,
    preparer_splits_3_voies,
    sauvegarder_json_atomique,
)

ROOT_DIR = Path(__file__).resolve().parent.parent.parent


def _creer_faux_depot(tmp_path: Path) -> Path:
    depot = tmp_path / "depot_sim"
    (depot / "code").mkdir(parents=True)
    (depot / "docs").mkdir(parents=True)
    (depot / "deploiement").mkdir(parents=True)

    (depot / "deploiement" / "secrets.md").write_text("SECRET_PROD_INTERDIT " * 30, encoding="utf-8")

    # 30 fonctions Python
    funcs = "\n\n".join(
        f"def calcul_metier_{i}(x: int) -> int:\n"
        f"    \"\"\"Fonction metier numero {i} pour tests de split 3-voies.\"\"\"\n"
        f"    return (x + {i}) * 3\n"
        for i in range(30)
    )
    (depot / "code" / "metier.py").write_text(funcs, encoding="utf-8")

    # 120 tickets JSONL (FR, EN, DARIJA, DARIJA_AR)
    lignes = []
    langues = ["FR", "EN", "DARIJA", "DARIJA_AR"]
    for i in range(120):
        lg = langues[i % 4]
        obj = {
            "id": f"TCK-{5000 + i}",
            "titre": f"Ticket smoke test numero {i} ({lg})",
            "date": "2026-07-01",
            "langue": lg,
            "filiale": "CASABLANCA",
            "priorite": "P2",
            "statut": "resolu",
            "categorie": "facturation",
            "client_vip": False,
            "module": "facturation/calcul.py",
            "fonction": "calculer_ttc",
            "code_erreur": f"ERR-FAC-{(i % 6) + 1:03d}",
            "assigne_a": "AGT-01000",
            "canal": "gmail",
            "description": f"Description detaillee du ticket {i} en langue {lg} pour verifier la disjonction calibration/validation/test.",
            "echanges": [],
            "log": "",
            "diagnostic": f"Diagnostic complet du cas {i} sur le module facturation.",
            "resolution": f"Resolution validee par pytest pour le ticket {i}.",
        }
        lignes.append(json.dumps(obj, ensure_ascii=False))
    (depot / "docs" / "tickets.jsonl").write_text("\n".join(lignes) + "\n", encoding="utf-8")
    return depot


def test_splits_3_voies_strictement_disjoints_et_imbriques(tmp_path: Path) -> None:
    depot = _creer_faux_depot(tmp_path)
    out_dir = tmp_path / "splits_out"

    jeux, val_corpus, test_corpus, manifest = preparer_splits_3_voies(
        source=depot,
        tailles_calibration=(32, 48, 64),
        val_ratio=0.16,
        test_ratio=0.16,
        seed=42,
        format_sortie="text",
        save_dir=out_dir,
    )

    assert manifest["disjonction_sha256_verifiee"] is True
    assert len(jeux[32]) == 32
    assert len(jeux[48]) == 48
    assert len(jeux[64]) == 64
    assert jeux[48][:32] == jeux[32]
    assert jeux[64][:48] == jeux[48]

    set_calib = set(jeux[64])
    set_val = {t for lst in val_corpus.values() for t in lst}
    set_test = {t for lst in test_corpus.values() for t in lst}

    assert len(set_val) >= 10
    assert len(set_test) >= 10
    assert set_calib.isdisjoint(set_val)
    assert set_calib.isdisjoint(set_test)
    assert set_val.isdisjoint(set_test)

    for txt in set_calib | set_val | set_test:
        assert "SECRET_PROD_INTERDIT" not in txt

    assert (out_dir / "calibration_64.jsonl").exists()
    assert (out_dir / "validation_ppl.json").exists()
    assert (out_dir / "test_ppl.json").exists()
    assert (out_dir / "splits_3voies_manifest.json").exists()


def test_construction_grilles_smoke_smart27_full60() -> None:
    g_smoke = construire_grille_configs("smoke")
    assert len(g_smoke) == 2
    assert (g_smoke[0]["desc_act"], g_smoke[0]["sym"], g_smoke[0]["n_calibration"], g_smoke[0]["group_size"]) == (
        False,
        True,
        128,
        128,
    )
    assert (g_smoke[1]["desc_act"], g_smoke[1]["sym"], g_smoke[1]["n_calibration"], g_smoke[1]["group_size"]) == (
        True,
        False,
        256,
        32,
    )

    g_27 = construire_grille_configs("smart27")
    assert len(g_27) == 27
    assert len({c["config_id"] for c in g_27}) == 27

    g_60 = construire_grille_configs("full60")
    assert len(g_60) == 60
    assert len({c["config_id"] for c in g_60}) == 60

    lot_1 = construire_grille_configs("full60", filtre_variante=(False, True))
    assert len(lot_1) == 15
    assert all(c["desc_act"] is False and c["sym"] is True for c in lot_1)


def test_execution_incrementale_atomique_reprise_et_gestion_erreur(tmp_path: Path) -> None:
    ref_fp16: Dict[str, Any] = {
        "nom": "FP16 (Reference)",
        "modele": "mock/model",
        "perplexite": 6.50,
        "vram_allouee_go": 15.1,
        "vram_pic_go": 15.4,
        "temps_eval_sec": 90.0,
        "par_categorie": {"code": {"perplexite": 4.2, "nb_tokens_evalues": 1000}},
    }
    jeux = {128: ["a"] * 128, 256: ["b"] * 256}
    val_corpus = {"code": ["def f(): return 1"]}
    configs = construire_grille_configs("smoke")

    appels_quantif = []

    def fake_quantize(**kwargs: Any) -> Dict[str, Any]:
        appels_quantif.append((kwargs["desc_act"], kwargs["sym"], kwargs["group_size"]))
        Path(kwargs["output_dir"]).mkdir(parents=True, exist_ok=True)
        (Path(kwargs["output_dir"]) / "dummy.safetensors").write_bytes(b"0" * 16)
        if kwargs["desc_act"] is True and kwargs["sym"] is False:
            raise RuntimeError("Simulated OOM on heavy config")
        return {
            "temps_quantif_sec": 720.0,
            "pic_vram_quantif_go": 11.4,
            "taille_disque_go": 5.57,
            "taille_theorique_go": 5.57,
        }

    def fake_eval(**kwargs: Any) -> Dict[str, Any]:
        return {
            "perplexite": 6.58,
            "temps_eval_sec": 110.0,
            "vram_allouee_go": 5.6,
            "vram_pic_go": 6.2,
            "taille_disque_go": 5.57,
            "par_categorie": {"code": {"perplexite": 4.25, "nb_tokens_evalues": 1000}},
        }

    def fake_sanity(_dir: Any) -> Dict[str, Any]:
        return {"ok": True, "backend": "mock", "temps_gen_sanity_sec": 12.0, "exemples": []}

    json_path = tmp_path / "run" / "smoke_test_report.json"
    md_path = tmp_path / "run" / "smoke_test_report.md"

    etat, stats1 = executer_grille_incrementale(
        model_in="mock/model",
        jeux_calibration=jeux,
        val_corpus=val_corpus,
        configs=configs,
        ref_fp16=ref_fp16,
        json_path=json_path,
        md_path=md_path,
        tmp_root=tmp_path / "tmp",
        run_id="test_run",
        quantize_fn=fake_quantize,
        eval_gptq_fn=fake_eval,
        sanity_gen_fn=fake_sanity,
    )

    assert stats1 == {"executees": 1, "ignorees_reprise": 0, "echecs": 1}
    assert json_path.exists() and md_path.exists()
    assert not json_path.with_name(json_path.name + ".tmp").exists()
    assert etat["configurations"][0]["statut"] == "termine"
    assert etat["configurations"][1]["statut"] == "echec"
    assert "Simulated OOM" in etat["configurations"][1]["erreur"]
    # Nettoyage tmp verifie
    assert not (tmp_path / "tmp" / configs[0]["config_id"]).exists()

    # Reprise sans reessayer les echecs -> 0 execution, 2 ignorees
    etat2, stats2 = executer_grille_incrementale(
        model_in="mock/model",
        jeux_calibration=jeux,
        val_corpus=val_corpus,
        configs=configs,
        ref_fp16=ref_fp16,
        json_path=json_path,
        md_path=md_path,
        tmp_root=tmp_path / "tmp",
        run_id="test_run",
        reessayer_echecs=False,
        quantize_fn=fake_quantize,
        eval_gptq_fn=fake_eval,
        sanity_gen_fn=fake_sanity,
    )
    assert stats2 == {"executees": 0, "ignorees_reprise": 2, "echecs": 0}
    assert len(appels_quantif) == 2

    md_txt = generer_rapport_smoke_markdown(etat2)
    assert "Projection Kaggle" in md_txt
    assert "smart27" in md_txt and "full60" in md_txt


def test_projections_kaggle_calcul_coherence() -> None:
    res = [
        {"statut": "termine", "temps_total_sec": 900.0, "group_size": 128, "taille_disque_go": 5.57, "desc_act": False, "sym": True},
        {"statut": "termine", "temps_total_sec": 1380.0, "group_size": 32, "taille_disque_go": 5.95, "desc_act": True, "sym": False},
    ]
    proj = calculer_projections_kaggle(res, temps_fp16_eval_sec=120.0)
    assert proj["calculable"] is True
    assert proj["temps_par_config_min"]["min"] == 15.0
    assert proj["temps_par_config_min"]["max"] == 23.0
    assert proj["disque"]["depasse_kaggle_working_20go"] is True
    assert proj["projection_smart27"]["heures_total_moy"] < proj["projection_full60"]["heures_total_moy"]
    assert proj["verdict_automatique"] in (
        "SMART27_RECOMMANDE_OU_FULL60_2_COMPTES",
        "SMART27_FORTEMENT_RECOMMANDE",
    )


def test_notebook_smoke_test_valide_et_syntaxe_python_ok() -> None:
    nb_path = ROOT_DIR / "brique2_serving" / "kaggle_gptq_smoke_test.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 6

    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            code_sans_magics = "\n".join(
                ligne for ligne in "".join(cell["source"]).splitlines() if not ligne.lstrip().startswith("!")
            )
            ast.parse(code_sans_magics)


def test_identifiant_empreinte_disque_et_chargement_etat(tmp_path: Path) -> None:
    """Verifie identifiant_config, empreinte_parametres_config, mesurer_disque_libre_go et charger_etat_experiences."""
    assert identifiant_config(False, True, 192, -1) == "gptq_b4_da0_sym1_c192_gsrow"
    assert identifiant_config(True, False, 192, 32) == "gptq_b4_da1_sym0_c192_gs32"

    cfg_a = {"bits": 4, "desc_act": False, "sym": True, "n_calibration": 192, "group_size": 32}
    cfg_b = {"bits": 4, "desc_act": True, "sym": True, "n_calibration": 192, "group_size": 32}
    fp1 = empreinte_parametres_config(cfg_a, model_in="moteur_darija", seed=42)
    fp2 = empreinte_parametres_config(cfg_a, model_in="moteur_darija", seed=42)
    fp3 = empreinte_parametres_config(cfg_b, model_in="moteur_darija", seed=42)
    assert fp1 == fp2 and fp1 != fp3

    disque = mesurer_disque_libre_go(tmp_path)
    assert disque["total_go"] > 0 and disque["libre_go"] >= 0

    assert charger_etat_experiences(tmp_path / "inexistant.json") is None
    corrompu = tmp_path / "corrompu.json"
    corrompu.write_text("{json invalide", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        charger_etat_experiences(corrompu)
    valide = tmp_path / "ok.json"
    valide.write_text(json.dumps({"run_id": "smoke_ok", "configurations": []}), encoding="utf-8")
    assert charger_etat_experiences(valide)["run_id"] == "smoke_ok"
