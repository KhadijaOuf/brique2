"""Tests unitaires pytest pour `brique2_serving/eval_pass_at_1.py`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from brique2_serving.eval_pass_at_1 import (
    calculer_stats_proportion,
    charger_taches_pass_at_1,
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


def test_extraire_code_cas_limites_et_jeu_pass_at_1_reel(tmp_path: Path) -> None:
    """Verifie les cas limites d'extraction de code, McNemar identique et le jeu reel test_pass_at_1.jsonl."""
    # Plusieurs blocs markdown -> selectionne celui qui definit entry_point
    multi = (
        "Exemple:\n```python\ndef autre():\n    return 0\n```\n"
        "Solution:\n```python\ndef cible(n):\n    return n + 1\n```\n"
    )
    assert "def cible" in extraire_code_python(multi, entry_point="cible")
    # Sans balises markdown
    brut = "Explication rapide\ndef f(x):\n    return x\n"
    assert extraire_code_python(brut).startswith("def f(x):")
    assert extraire_code_python("") == ""

    # Fichier invalide (cle obligatoire manquante)
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"task_id": "X1", "prompt": "p"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="manquante"):
        charger_taches_pass_at_1(bad)

    # Jeu officiel test_pass_at_1.jsonl present et bien forme
    reel = Path(__file__).resolve().parent.parent / "eval_datasets_gptq" / "test_pass_at_1.jsonl"
    taches = charger_taches_pass_at_1(reel)
    assert len(taches) >= 10
    assert all("entry_point" in t and "tests" in t for t in taches)

    # McNemar sur deux modeles identiques -> non significatif
    ev = evaluer_solutions_pass_at_1(
        [
            {"task_id": "T1", "prompt": "p", "entry_point": "ok", "tests": "assert ok() == 1"},
            {"task_id": "T2", "prompt": "p", "entry_point": "ok", "tests": "assert ok() == 1"},
        ],
        lambda _t: "def ok(): return 1",
    )
    mc = comparer_pass_at_1_mcnemar(ev, ev)
    assert mc["a_seul_ok"] == 0 and mc["b_seul_ok"] == 0
    assert mc["significatif_5pct"] is False
