"""Tests unitaires pytest pour `brique2_serving/compare_perplexity.py`."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from brique2_serving.compare_perplexity import (
    calculer_perplexite_sur_textes,
    charger_corpus_evaluation,
    comparer_resultats,
    evaluer_modele_sur_corpus,
    generer_rapport_markdown,
    liberer_memoire_gpu,
    mesurer_taille_disque_go,
    mesurer_vram_go,
    reinitialiser_pic_vram,
    sauvegarder_rapport_json,
)

ROOT_DIR = Path(__file__).resolve().parent.parent.parent


def test_charger_corpus_evaluation_formats_et_erreurs(tmp_path: Path) -> None:
    """Verifie tous les formats d'entree supportes (dict, JSON, JSONL, dossier, liste, erreurs)."""
    # 1. Mapping direct
    d = charger_corpus_evaluation({"code": ["def f(): pass", ""], "fr": ["Bonjour"]})
    assert d == {"code": ["def f(): pass"], "fr": ["Bonjour"]}

    # 2. Liste brute
    lst = charger_corpus_evaluation(["texte 1", "   ", "texte 2"])
    assert lst == {"global": ["texte 1", "texte 2"]}

    # 3. Fichiers JSON officiels validation_ppl.json et test_ppl.json
    val_path = ROOT_DIR / "brique2_serving" / "eval_datasets_gptq" / "validation_ppl.json"
    test_path = ROOT_DIR / "brique2_serving" / "eval_datasets_gptq" / "test_ppl.json"
    val_c = charger_corpus_evaluation(val_path)
    test_c = charger_corpus_evaluation(test_path)
    assert {"code", "darija_ar", "darija_arabizi", "en", "fr"}.issubset(val_c.keys())
    assert {"code", "darija_ar", "darija_arabizi", "en", "fr"}.issubset(test_c.keys())

    # 4. Fichier JSON liste de dicts
    json_list_p = tmp_path / "eval_list.json"
    json_list_p.write_text(
        json.dumps([{"texte": "Extrait Python 1 pour eval."}, {"text": "Extrait FR 2 pour eval."}]),
        encoding="utf-8",
    )
    res_list = charger_corpus_evaluation(json_list_p)
    assert res_list == {"global": ["Extrait Python 1 pour eval.", "Extrait FR 2 pour eval."]}

    # 5. Dossier de fichiers texte / Python
    dir_p = tmp_path / "mini_depot"
    (dir_p / "tickets").mkdir(parents=True)
    (dir_p / "tickets" / "sample.py").write_text(
        "def calcul_facture(montant, tva=0.2):\n    return round(montant * (1.0 + tva), 2)\n" * 4,
        encoding="utf-8",
    )
    res_dir = charger_corpus_evaluation(dir_p)
    assert len(res_dir) >= 1

    # 6. Erreurs attendues
    with pytest.raises(FileNotFoundError):
        charger_corpus_evaluation(tmp_path / "introuvable.json")
    with pytest.raises(ValueError):
        charger_corpus_evaluation([])
    with pytest.raises(ValueError):
        charger_corpus_evaluation({"code": ["   "]})


def test_mesurer_taille_disque_vram_et_sauvegarder_json(tmp_path: Path) -> None:
    """Verifie la mesure disque, les helpers VRAM CPU-safe et la sauvegarde JSON."""
    sub = tmp_path / "model_dir"
    sub.mkdir()
    (sub / "a.bin").write_bytes(b"0" * (1024 * 1024))  # 1 MiB
    taille_go = mesurer_taille_disque_go(sub)
    assert taille_go > 0.0
    assert mesurer_taille_disque_go(tmp_path / "absent") == 0.0

    # Helpers GPU doivent rester sans erreur meme sur CPU
    liberer_memoire_gpu()
    reinitialiser_pic_vram()
    vram = mesurer_vram_go()
    assert {"vram_allouee_go", "vram_pic_go", "nb_gpus"}.issubset(vram.keys())

    rapport = {"ok": True, "ppl": 7.55}
    out_json = tmp_path / "nested" / "rapport.json"
    saved = sauvegarder_rapport_json(rapport, out_json)
    assert saved == out_json and out_json.exists()
    assert json.loads(out_json.read_text(encoding="utf-8")) == rapport


def test_comparer_resultats_tous_verdicts_et_export_md(tmp_path: Path) -> None:
    """Verifie tous les seuils de verdict (EXCELLENT, BON, ACCEPTABLE, DEGRADE) et l'export Markdown."""
    ref = {"perplexite": 10.0, "vram_allouee_go": 16.0, "modele": "moteur_darija"}
    candidats = [
        {"nom": "c1", "group_size": 32, "perplexite": 10.05, "vram_allouee_go": 6.0},   # +0.5% -> EXCELLENT
        {"nom": "c2", "group_size": 64, "perplexite": 10.15, "vram_allouee_go": 5.7},   # +1.5% -> BON
        {"nom": "c3", "group_size": 128, "perplexite": 10.35, "vram_allouee_go": 5.5},  # +3.5% -> ACCEPTABLE
        {"nom": "c4", "group_size": -1, "perplexite": 10.80, "vram_allouee_go": 5.4},   # +8.0% -> DEGRADE
    ]
    comp = comparer_resultats(ref, candidats)
    verdicts = [r["verdict"] for r in comp["resultats_gptq"]]
    assert verdicts == ["EXCELLENT", "BON", "ACCEPTABLE", "DEGRADE"]
    assert comp["resultats_gptq"][0]["gain_vram_go"] == pytest.approx(10.0)
    assert comp["resultats_gptq"][0]["ratio_compression_vram"] == pytest.approx(2.67)

    md_out = tmp_path / "rapport_ppl.md"
    md = generer_rapport_markdown(comp, output_md_path=md_out)
    assert md_out.exists()
    assert "EXCELLENT" in md and "DEGRADE" in md

    with pytest.raises(ValueError):
        comparer_resultats({"perplexite": 0.0}, candidats)


def test_calculer_perplexite_fenetre_glissante_et_evaluer_corpus_stub() -> None:
    """Verifie mathematiquement le calcul strided sliding window (masque -100 et exp(NLL)) sans GPU."""
    torch = pytest.importorskip("torch")

    class _FakeTokenizer:
        eos_token = "<eos>"

        def __call__(self, texte: str, return_tensors: str = "pt", add_special_tokens: bool = False) -> dict[str, Any]:
            n_tok = max(2, len(texte.split()))
            return {"input_ids": torch.arange(n_tok, dtype=torch.long).unsqueeze(0)}

    class _FakeCausalModel(torch.nn.Module):
        def __init__(self, loss_constante: float = 1.0) -> None:
            super().__init__()
            self.dummy = torch.nn.Parameter(torch.zeros(1))
            self.loss_constante = loss_constante
            self.masques_vus: list[int] = []

        def forward(self, input_ids: Any, labels: Any) -> Any:
            self.masques_vus.append(int((labels == -100).sum().item()))
            return SimpleNamespace(loss=torch.tensor(self.loss_constante, dtype=torch.float32))

    tok = _FakeTokenizer()
    model = _FakeCausalModel(loss_constante=1.0)
    texte_long = " ".join(f"tok{i}" for i in range(25))

    res = calculer_perplexite_sur_textes(
        model=model,
        tokenizer=tok,
        textes=[texte_long],
        max_length=10,
        stride=5,
        device="cpu",
    )
    assert res["perplexite"] == pytest.approx(math.exp(1.0), rel=1e-3)
    assert res["nb_tokens_evalues"] == 24  # 25 tokens -> 24 predictions decalees sans double comptage
    # Sur les fenetres apres la premiere, les tokens de contexte chevauches doivent etre masques (-100)
    assert any(m > 0 for m in model.masques_vus[1:])

    eval_multi = evaluer_modele_sur_corpus(
        model=model,
        tokenizer=tok,
        eval_corpus={"code": [texte_long], "fr": [texte_long]},
        max_length=10,
        stride=5,
        device="cpu",
    )
    assert set(eval_multi["par_categorie"].keys()) == {"code", "fr"}
    assert eval_multi["global"]["perplexite"] == pytest.approx(math.exp(1.0), rel=1e-3)

    with pytest.raises(ValueError):
        calculer_perplexite_sur_textes(model, tok, [], max_length=10, stride=5, device="cpu")
    with pytest.raises(ValueError):
        calculer_perplexite_sur_textes(model, tok, [texte_long], max_length=10, stride=20, device="cpu")
