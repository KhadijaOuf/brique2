"""Tests de logique GPTQ sans quantification reelle sur GPU."""

from __future__ import annotations

from typing import Any, Dict

from brique2_serving.compare_perplexity import comparer_resultats, generer_rapport_markdown
from brique2_serving.quantize_gptq import (
    estimer_taille_modele_go,
    selectionner_group_size_optimal,
    verifier_compatibilite_vllm,
)


def test_estimation_taille_modele_selon_group_size() -> None:
    """Verifie l ordre des estimations memoire selon group_size et la plage attendue pour gs=128."""
    t_row = estimer_taille_modele_go(-1)
    t_256 = estimer_taille_modele_go(256)
    t_128 = estimer_taille_modele_go(128)
    t_64 = estimer_taille_modele_go(64)
    t_32 = estimer_taille_modele_go(32)

    assert t_row < t_256 < t_128 < t_64 < t_32
    # Verification coherence avec Calculs_Detailles_Tokens_KV_Cache_Dimensionnement_L4.pdf (~5.5 Go a gs=128)
    assert 5.3 <= t_128 <= 5.8


def test_comparaison_perplexite_et_selection_group_size_optimal() -> None:
    """Verifie les deltas PPL, verdicts et selection de group_size avec des mesures simulees."""
    ref_fp16: Dict[str, Any] = {
        "nom": "FP16 (Reference)",
        "modele": "Qwen/Qwen2.5-Coder-7B-Instruct",
        "perplexite": 6.40,
        "vram_allouee_go": 15.2,
        "nb_tokens_evalues": 12000,
    }
    candidats_gptq = [
        {"nom": "gs=-1", "group_size": -1, "n_calibration": 192, "perplexite": 6.95, "vram_allouee_go": 5.44, "taille_disque_go": 5.44},
        {"nom": "gs=256", "group_size": 256, "n_calibration": 192, "perplexite": 6.55, "vram_allouee_go": 5.51, "taille_disque_go": 5.51},
        {"nom": "gs=128", "group_size": 128, "n_calibration": 192, "perplexite": 6.48, "vram_allouee_go": 5.57, "taille_disque_go": 5.57},
        {"nom": "gs=64", "group_size": 64, "n_calibration": 192, "perplexite": 6.45, "vram_allouee_go": 5.70, "taille_disque_go": 5.70},
        {"nom": "gs=32", "group_size": 32, "n_calibration": 192, "perplexite": 6.44, "vram_allouee_go": 5.95, "taille_disque_go": 5.95},
    ]

    comp = comparer_resultats(ref_fp16, candidats_gptq)
    assert len(comp["resultats_gptq"]) == 5
    # gs=-1 a une degradation > 8% -> DEGRADE
    assert comp["resultats_gptq"][0]["verdict"] == "DEGRADE"
    # gs=128 a delta_ppl_pct = +1.25% -> BON
    assert comp["resultats_gptq"][2]["verdict"] == "BON"

    decision = selectionner_group_size_optimal(
        comp["resultats_gptq"],
        max_ppl_degradation_pct=2.0,
        max_vram_go=6.5,
    )
    assert decision["respecte_seuils"] is True
    assert decision["group_size_optimal"] in (64, 128)
    assert verifier_compatibilite_vllm(decision["group_size_optimal"])["compatible_marlin"] is True

    rapport_md = generer_rapport_markdown(comp)
    assert "FP16 (Reference)" in rapport_md
    assert "toute la ligne (-1)" in rapport_md
