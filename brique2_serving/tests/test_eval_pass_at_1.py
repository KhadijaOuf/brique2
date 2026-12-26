"""Tests unitaires pytest pour `brique2_serving/eval_pass_at_1.py`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from brique2_serving.eval_pass_at_1 import (
    calculer_stats_proportion,
    charger_taches_pass_at_1,
    comparer_bruit_cours,
    comparer_pass_at_1_mcnemar,
    estimateur_pass_at_k,
    evaluer_solutions_pass_at_1,
    executer_tache_isolee,
    extraire_code_python,
)


def test_extraction_code_et_timeout_isole() -> None:
    rep = "Voici la solution :\n```python\ndef carre(x):\n    return x * x\n```\nBonne journee."
    assert extraire_code_python(rep, entry_point="carre") == "def carre(x):\n    return x * x"

    res_ok = executer_tache_isolee("def carre(x):\n    return x * x", "assert carre(4) == 16", timeout_sec=3.0)
    assert res_ok["passed"] is True

    res_to = executer_tache_isolee("import time\ntime.sleep(5)", "assert True", timeout_sec=0.4)
    assert res_to["passed"] is False
    assert res_to["timeout"] is True


def test_stats_wilson_pass_at_k_et_mcnemar(tmp_path: Path) -> None:
    st = calculer_stats_proportion(40, 40)
    assert st["taux"] == 1.0
    assert st["erreur_type"] == 0.0
    assert 0.90 < st["ic_wilson_95"][0] < 0.93
    assert st["ic_wilson_95"][1] == 1.0

    assert round(estimateur_pass_at_k(10, 5, 1), 4) == 0.5
    assert estimateur_pass_at_k(10, 10, 5) == 1.0

    taches_path = tmp_path / "mini.jsonl"
    taches = [
        {
            "task_id": f"T{i}",
            "langue_prompt": "fr" if i % 2 == 0 else "darija_ar",
            "difficulte": "facile",
            "entry_point": "add1",
            "prompt": "Ajoute 1",
            "tests": "assert add1(2) == 3",
            "reference_solution": "def add1(x): return x + 1",
        }
        for i in range(8)
    ]
    taches_path.write_text("\n".join(json.dumps(t) for t in taches) + "\n", encoding="utf-8")
    chargees = charger_taches_pass_at_1(taches_path)

    eval_ok = evaluer_solutions_pass_at_1(chargees, lambda t: f"```python\n{t['reference_solution']}\n```")
    eval_ko = evaluer_solutions_pass_at_1(chargees, lambda _t: "def add1(x): return x")

    assert eval_ok["global"]["taux"] == 1.0
    assert eval_ko["global"]["taux"] == 0.0

    mc = comparer_pass_at_1_mcnemar(eval_ok, eval_ko)
    assert mc["a_seul_ok"] == 8 and mc["b_seul_ok"] == 0
    assert mc["significatif_5pct"] is True


def test_bruit_cours_sigma_et_regle_2sigma() -> None:
    # Verification exacte sur l'exemple du cours GenAI S3 slide 16 (p = 8/9, n = 9 -> sigma = 0.105)
    st_s3 = calculer_stats_proportion(8, 9)
    assert abs(st_s3["sigma"] - 0.1048) < 0.001

    # Exemple GenAI S1 slide 22 : HumanEval (n=164, 53.7% vs 61.6% -> ~1.5 sigma_ecart, dans le bruit)
    cmp_he = comparer_bruit_cours(0.537, 164, 0.616, 164)
    assert 5.3 <= cmp_he["sigma_ecart_pct"] <= 5.5
    assert 1.4 <= cmp_he["ratio_sigma"] <= 1.5
    assert cmp_he["au_dela_du_bruit"] is False
    assert cmp_he["verdict_cours"] == "dans_le_bruit"

    # Exemple reel E1 (45.0%) vs GT 16b (42.5%) sur n=40 -> 0.23 sigma_ecart (dans le bruit)
    cmp_e1 = comparer_bruit_cours(17 / 40, 40, 18 / 40, 40)
    assert abs(cmp_e1["sigma_ecart_pct"] - 11.09) < 0.05
    assert cmp_e1["au_dela_du_bruit"] is False

    # Cas significatif (>= 2 sigma_ecart) : 40% vs 80% sur n=40
    cmp_sig = comparer_bruit_cours(0.40, 40, 0.80, 40)
    assert cmp_sig["au_dela_du_bruit"] is True
    assert cmp_sig["verdict_cours"] == "gain_significatif"
