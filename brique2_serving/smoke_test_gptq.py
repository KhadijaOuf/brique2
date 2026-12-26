"""Brique 2 — Smoke Test & Orchestrateur de Faisabilite Kaggle pour GPTQ INT4.

Permet de valider de bout en bout le protocole experimental GPTQ sur Kaggle GPU T4 x2
AVANT la livraison du modele fine-tune `moteur_darija/` (Brique 1), en mesurant :
1. Le split strict en 3 ensembles disjoints (Calibration 128 ⊂ 192 ⊂ 256 / Validation / Test)
   avec controle SHA-256 (0 chevauchement).
2. La baseline FP16 (temps de chargement, PPL globale + par categorie, pic VRAM).
3. Deux configurations GPTQ extremales en mode `smoke` :
   - Borne rapide (cible prod vLLM/Marlin) : desc_act=False, sym=True,  calib=128, group_size=128
   - Borne lourde (pire cas temps/VRAM)    : desc_act=True,  sym=False, calib=256, group_size=32
4. La sauvegarde incrementale atomique (`*.tmp` -> `os.replace`) et la reprise (`resume`).
5. Le controle de generation (sanity check Python/FR/Darija) et la projection chiffree
   sur Kaggle pour `smart27` (27 configs) vs `full60` (60 configs).
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import random
import shutil
import time
import traceback
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from brique2_serving.calibration_data import (
    CALIBRATION_SIZES,
    DEFAULT_CATEGORY_WEIGHTS,
    _augmenter_par_sous_decoupage,
    _filtrer_et_formater_ordonnes,
    collecter_extraits_depot,
    ordonner_extraits_stratifies,
)
from brique2_serving.compare_perplexity import (
    _obtenir_device_entree,
    comparer_resultats,
    evaluer_modele_fp16,
    evaluer_modele_gptq,
    liberer_memoire_gpu,
    mesurer_vram_go,
)
from brique2_serving.quantize_gptq import (
    GROUP_SIZES_DEFAUT,
    MODEL_IN,
    detecter_environnement_gpu,
    estimer_taille_modele_go,
    quantifier_modele_gptq,
    verifier_compatibilite_vllm,
)

logger = logging.getLogger(__name__)

KAGGLE_SESSION_MAX_H = 12.0
KAGGLE_SESSION_SAFE_H = 10.5
KAGGLE_WEEKLY_QUOTA_H = 30.0
KAGGLE_WORKING_MAX_GO = 20.0

SANITY_PROMPTS_DEFAUT: List[Dict[str, str]] = [
    {
        "id": "python",
        "langue": "code",
        "prompt": "def calculer_tva(montant_ht: float, taux: float = 0.20) -> float:\n    \"\"\"Calcule le montant TVA arrondi a 2 decimales.\"\"\"\n",
    },
    {
        "id": "fr",
        "langue": "fr",
        "prompt": "Explique brievement pourquoi on utilise Decimal au lieu de float pour calculer une facture en MAD :",
    },
    {
        "id": "darija",
        "langue": "darija",
        "prompt": "Salam, chnahiya lfarq bin group_size=128 w group_size=-1 f GPTQ ? Jawbni b darija khfifa :",
    },
]


# ==============================================================================
# 1. Utilitaires disque, JSON atomique et reprise (resume)
# ==============================================================================


def mesurer_disque_libre_go(chemin: Union[str, Path]) -> Dict[str, float]:
    """Retourne l'espace total, utilise et libre (Go base 10) pour un chemin donne."""
    cible = Path(chemin)
    while not cible.exists() and cible.parent != cible:
        cible = cible.parent
    usage = shutil.disk_usage(str(cible))
    return {
        "total_go": round(usage.total / 1e9, 2),
        "utilise_go": round(usage.used / 1e9, 2),
        "libre_go": round(usage.free / 1e9, 2),
    }


def sauvegarder_json_atomique(data: Any, path: Union[str, Path]) -> Path:
    """Ecrit un fichier JSON de facon atomique (ecriture temporaire puis os.replace)."""
    cible = Path(path)
    cible.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cible.with_name(cible.name + ".tmp")
    contenu = json.dumps(data, ensure_ascii=False, indent=2)
    with tmp_path.open("w", encoding="utf-8") as fh:
        fh.write(contenu)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(str(tmp_path), str(cible))
    return cible


def identifiant_config(
    desc_act: bool,
    sym: bool,
    n_calibration: int,
    group_size: int,
    bits: int = 4,
) -> str:
    """Genere un identifiant deterministe et lisible pour une configuration GPTQ."""
    gs_tag = "row" if group_size == -1 else str(group_size)
    da_tag = "da1" if desc_act else "da0"
    sym_tag = "sym1" if sym else "sym0"
    return f"gptq_b{bits}_{da_tag}_{sym_tag}_c{n_calibration}_gs{gs_tag}"


def empreinte_parametres_config(cfg: Mapping[str, Any], model_in: str, seed: int) -> str:
    """Empreinte canonique des parametres pour verifier la reprise exacte."""
    payload = {
        "model_in": str(model_in),
        "seed": int(seed),
        "bits": int(cfg.get("bits", 4)),
        "desc_act": bool(cfg["desc_act"]),
        "sym": bool(cfg["sym"]),
        "n_calibration": int(cfg["n_calibration"]),
        "group_size": int(cfg["group_size"]),
    }
    raw = json.dumps(payload, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def charger_etat_experiences(json_path: Union[str, Path]) -> Optional[Dict[str, Any]]:
    """Charge un fichier de resultats existant si present, sinon retourne None."""
    cible = Path(json_path)
    if not cible.exists():
        return None
    return json.loads(cible.read_text(encoding="utf-8"))


# ==============================================================================
# 2. Preparation des 3 splits strictement disjoints (Calibration / Validation / Test)
# ==============================================================================


def preparer_splits_3_voies(
    source: Union[str, Path],
    tailles_calibration: Iterable[int] = CALIBRATION_SIZES,
    val_ratio: float = 0.16,
    test_ratio: float = 0.16,
    tokenizer: Any = None,
    max_seq_len: int = 1024,
    seed: int = 42,
    masquer_secrets_actif: bool = True,
    format_sortie: str = "auto",
    save_dir: Optional[Union[str, Path]] = None,
) -> Tuple[Dict[int, List[Any]], Dict[str, List[str]], Dict[str, List[str]], Dict[str, Any]]:
    """Construit 3 ensembles strictement disjoints (Calibration / Validation / Test).

    Garantit par verification SHA-256 :
    - `calibration ∩ validation = ∅`
    - `calibration ∩ test = ∅`
    - `validation ∩ test = ∅`
    - Inclusion stricte : `jeux[128] ⊂ jeux[192] ⊂ jeux[256]` (y compris en mode tokenized).
    """
    if not (0.05 <= val_ratio <= 0.35 and 0.05 <= test_ratio <= 0.35):
        raise ValueError("val_ratio et test_ratio doivent etre compris entre 0.05 et 0.35.")
    if val_ratio + test_ratio >= 0.55:
        raise ValueError("val_ratio + test_ratio doit rester inferieur a 0.55 pour preserver le pool calibration.")

    tailles_triees = sorted({int(t) for t in tailles_calibration})
    if not tailles_triees:
        raise ValueError("tailles_calibration ne peut pas etre vide.")
    taille_max = tailles_triees[-1]

    extraits = collecter_extraits_depot(
        depot_dir=source,
        masquer_secrets_actif=masquer_secrets_actif,
        decoupage_semantique=True,
        filtrer_injections_prompt=True,
        normaliser_darija_arabizi=True,
        ratio_json_brut=0.30,
    )
    if not extraits:
        raise ValueError(f"Aucun extrait exploitable trouve dans '{source}'.")

    par_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for item in extraits:
        par_cat[item["categorie"]].append(item)

    rng = random.Random(seed + 2026)
    pool_calib: List[Dict[str, Any]] = []
    val_corpus: Dict[str, List[str]] = {}
    test_corpus: Dict[str, List[str]] = {}

    for cat in sorted(par_cat.keys()):
        items = list(par_cat[cat])
        rng.shuffle(items)
        n_total = len(items)
        if n_total < 4:
            pool_calib.extend(items)
            continue

        n_val = max(1, int(round(n_total * val_ratio)))
        n_test = max(1, int(round(n_total * test_ratio)))
        # Garantit au moins la moitie de la categorie dans le pool calibration
        while n_val + n_test > n_total // 2 and (n_val > 1 or n_test > 1):
            if n_test >= n_val and n_test > 1:
                n_test -= 1
            elif n_val > 1:
                n_val -= 1

        val_items = items[:n_val]
        test_items = items[n_val : n_val + n_test]
        calib_items = items[n_val + n_test :]

        val_corpus[cat] = [x["texte"] for x in val_items]
        test_corpus[cat] = [x["texte"] for x in test_items]
        pool_calib.extend(calib_items)

    # Verification d'absence totale de chevauchement exact (SHA-256)
    def _hashes(textes: Iterable[str]) -> set[str]:
        return {hashlib.sha256(t.encode("utf-8")).hexdigest() for t in textes}

    h_calib = _hashes(x["texte"] for x in pool_calib)
    h_val = _hashes(t for lst in val_corpus.values() for t in lst)
    h_test = _hashes(t for lst in test_corpus.values() for t in lst)

    assert h_calib.isdisjoint(h_val), "Fuite detectee entre Calibration et Validation !"
    assert h_calib.isdisjoint(h_test), "Fuite detectee entre Calibration et Test !"
    assert h_val.isdisjoint(h_test), "Fuite detectee entre Validation et Test !"

    nb_sub_chunks = 0
    if len(pool_calib) < taille_max:
        avant = len(pool_calib)
        pool_augmente = _augmenter_par_sous_decoupage(pool_calib, cible=taille_max, min_chars=64)
        # Filtre tout sous-chunk qui correspondrait exactement a un extrait de Validation ou Test
        h_holdout = h_val | h_test
        pool_calib = [
            x for x in pool_augmente
            if hashlib.sha256(x["texte"].encode("utf-8")).hexdigest() not in h_holdout
        ]
        nb_sub_chunks = max(0, len(pool_calib) - avant)

    # Re-verification SHA-256 definitive APRES sous-decoupage (garantit disjonction_sha256_verifiee)
    h_calib = _hashes(x["texte"] for x in pool_calib)
    assert h_calib.isdisjoint(h_val), "Fuite detectee entre Calibration (post sub-chunk) et Validation !"
    assert h_calib.isdisjoint(h_test), "Fuite detectee entre Calibration (post sub-chunk) et Test !"

    ordonnes = ordonner_extraits_stratifies(
        pool_calib,
        seed=seed,
        poids_categories=DEFAULT_CATEGORY_WEIGHTS,
    )
    selection_max, formates_max = _filtrer_et_formater_ordonnes(
        ordonnes=ordonnes,
        taille_max=taille_max,
        tokenizer=tokenizer,
        max_seq_len=max_seq_len,
        format_sortie=format_sortie,
    )

    jeux_calib: Dict[int, List[Any]] = {}
    stats_tailles: Dict[str, Any] = {}
    for n in tailles_triees:
        n_eff = min(n, len(formates_max))
        jeux_calib[n] = formates_max[:n_eff]
        sous_sel = selection_max[:n_eff]
        stats_tailles[str(n)] = {
            "nb_effectif": n_eff,
            "categories": dict(Counter(x["categorie"] for x in sous_sel)),
            "rendus": dict(Counter(x.get("rendu", "texte") for x in sous_sel)),
        }

    # Statistiques de volume (caracteres & tokens approximatifs / reels si tokenizer fourni)
    def _stats_corpus(corpus: Mapping[str, Sequence[str]]) -> Dict[str, Any]:
        par_c: Dict[str, Dict[str, int]] = {}
        tot_textes = 0
        tot_chars = 0
        tot_tokens = 0
        for cat, lst in corpus.items():
            chars = sum(len(t) for t in lst)
            if tokenizer is not None:
                toks = sum(len(tokenizer(t, add_special_tokens=False)["input_ids"]) for t in lst)
            else:
                toks = int(round(chars / 3.8))
            par_c[cat] = {"nb_textes": len(lst), "nb_chars": chars, "nb_tokens_est": toks}
            tot_textes += len(lst)
            tot_chars += chars
            tot_tokens += toks
        return {
            "nb_textes_total": tot_textes,
            "nb_chars_total": tot_chars,
            "nb_tokens_total": tot_tokens,
            "tokens_exacts": tokenizer is not None,
            "par_categorie": par_c,
        }

    manifest: Dict[str, Any] = {
        "source": str(source),
        "seed": seed,
        "val_ratio": val_ratio,
        "test_ratio": test_ratio,
        "nb_extraits_total_depot": len(extraits),
        "nb_pool_calibration": len(pool_calib),
        "nb_sub_chunks_ajoutes": nb_sub_chunks,
        "nb_secrets_masques_total": sum(int(x.get("nb_secrets_masques", 0)) for x in extraits),
        "disjonction_sha256_verifiee": True,
        "calibration_tailles": stats_tailles,
        "validation": _stats_corpus(val_corpus),
        "test": _stats_corpus(test_corpus),
    }

    if save_dir is not None:
        dossier = Path(save_dir)
        dossier.mkdir(parents=True, exist_ok=True)
        for n in tailles_triees:
            n_eff = min(n, len(selection_max))
            lignes = [
                json.dumps(
                    {
                        "id": x["id"],
                        "source": x["source"],
                        "categorie": x["categorie"],
                        "canal": x.get("canal", x["categorie"]),
                        "rendu": x.get("rendu", "texte"),
                        "texte": x["texte"],
                    },
                    ensure_ascii=False,
                )
                for x in selection_max[:n_eff]
            ]
            (dossier / f"calibration_{n}.jsonl").write_text("\n".join(lignes) + "\n", encoding="utf-8")

        sauvegarder_json_atomique(val_corpus, dossier / "validation_ppl.json")
        sauvegarder_json_atomique(test_corpus, dossier / "test_ppl.json")
        sauvegarder_json_atomique(manifest, dossier / "splits_3voies_manifest.json")

    return jeux_calib, val_corpus, test_corpus, manifest


# ==============================================================================
# 3. Constructeur de grilles (smoke / smart27 / full60)
# ==============================================================================


def construire_grille_configs(
    profil: str = "smoke",
    tailles_calibration: Sequence[int] = CALIBRATION_SIZES,
    group_sizes: Sequence[int] = GROUP_SIZES_DEFAUT,
    n_calib_ablation: int = 192,
    filtre_variante: Optional[Tuple[bool, bool]] = None,
) -> List[Dict[str, Any]]:
    """Construit la liste ordonnee des configurations GPTQ a executer.

    Profils disponibles :
    - `smoke`   : 2 configurations extremales (rapide cible prod + lourde pire cas)
                  pour chronometrer Kaggle et valider reprise/VRAM/disque (~35-45 min).
    - `smart27` : 27 configurations (grille complete 3x5=15 sur `(False, True)` +
                  ablation controlee 3x4=12 sur les 3 autres variantes `(desc_act, sym)`
                  pour `group_size ∈ {-1, 128, 64, 32}` a `n_calib_ablation`).
    - `full60`  : grille cartesienne complete `4 x 3 x 5 = 60` configurations
                  (filtrable par `filtre_variante=(desc_act, sym)` en 4 lots de 15).
    """
    profil_norm = profil.strip().lower()
    configs: List[Dict[str, Any]] = []

    if profil_norm == "smoke":
        configs = [
            {
                "role": "borne_rapide_prod",
                "desc_act": False,
                "sym": True,
                "n_calibration": min(tailles_calibration),
                "group_size": 128,
                "bits": 4,
            },
            {
                "role": "borne_lourde_pire_cas",
                "desc_act": True,
                "sym": False,
                "n_calibration": max(tailles_calibration),
                "group_size": 32,
                "bits": 4,
            },
        ]
    elif profil_norm == "smart27":
        # Variante 1 (cible prod vLLM/Marlin) : grille complete 3 x 5 = 15
        for n_calib in sorted(tailles_calibration):
            for gs in group_sizes:
                configs.append(
                    {
                        "role": "grille_principale_marlin",
                        "desc_act": False,
                        "sym": True,
                        "n_calibration": int(n_calib),
                        "group_size": int(gs),
                        "bits": 4,
                    }
                )
        # Variantes 2, 3, 4 : ablation controlee sur les 4 group_size cles (3 x 4 = 12)
        gs_ablation = [g for g in (-1, 128, 64, 32) if g in group_sizes] or list(group_sizes)
        for desc_act, sym in ((True, True), (False, False), (True, False)):
            for gs in gs_ablation:
                configs.append(
                    {
                        "role": "ablation_variante",
                        "desc_act": desc_act,
                        "sym": sym,
                        "n_calibration": int(n_calib_ablation),
                        "group_size": int(gs),
                        "bits": 4,
                    }
                )
    elif profil_norm == "full60":
        variantes = [
            (False, True),
            (True, True),
            (False, False),
            (True, False),
        ]
        for desc_act, sym in variantes:
            for n_calib in sorted(tailles_calibration):
                for gs in group_sizes:
                    configs.append(
                        {
                            "role": "grille_complete_60",
                            "desc_act": desc_act,
                            "sym": sym,
                            "n_calibration": int(n_calib),
                            "group_size": int(gs),
                            "bits": 4,
                        }
                    )
    else:
        raise ValueError(f"Profil inconnu '{profil}'. Choisir parmi : 'smoke', 'smart27', 'full60'.")

    if filtre_variante is not None:
        da_f, sym_f = bool(filtre_variante[0]), bool(filtre_variante[1])
        configs = [c for c in configs if c["desc_act"] == da_f and c["sym"] == sym_f]

    for c in configs:
        c["config_id"] = identifiant_config(
            desc_act=c["desc_act"],
            sym=c["sym"],
            n_calibration=c["n_calibration"],
            group_size=c["group_size"],
            bits=c["bits"],
        )
        c["compatibilite"] = verifier_compatibilite_vllm(
            group_size=c["group_size"],
            bits=c["bits"],
            desc_act=c["desc_act"],
            sym=c["sym"],
        )
    return configs


# ==============================================================================
# 4. Sanity check de generation sur checkpoint quantifie
# ==============================================================================


def executer_sanity_generation(
    model_gptq_dir: Union[str, Path],
    prompts: Sequence[Mapping[str, str]] = SANITY_PROMPTS_DEFAUT,
    max_new_tokens: int = 48,
    device_map: str = "auto",
) -> Dict[str, Any]:
    """Verifie qu'un checkpoint quantifie charge et genere du texte coherent (Python/FR/Darija)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    model_path = str(model_gptq_dir)
    liberer_memoire_gpu()

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    backend_utilise = "gptqmodel"
    import torch

    is_pre_ampere = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] < 8
    try:
        from gptqmodel import GPTQModel  # type: ignore

        try:
            model = GPTQModel.load(model_path, device="cuda:0" if device_map == "auto" else device_map, trust_remote_code=True)
        except TypeError:
            model = GPTQModel.load(model_path, device_map=device_map, trust_remote_code=True)
        if is_pre_ampere:
            for mod in (model, getattr(model, "model", None)):
                if mod is not None and hasattr(mod, "to"):
                    try:
                        mod.to(torch.float16)
                    except Exception:
                        pass
    except Exception:
        backend_utilise = "transformers"
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=torch.float16,
            device_map=device_map,
            trust_remote_code=True,
        )

    model.eval()
    target_device = _obtenir_device_entree(model)

    sorties: List[Dict[str, Any]] = []
    tous_non_vides = True
    for item in prompts:
        enc = tokenizer(item["prompt"], return_tensors="pt").to(target_device)
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        nouveaux = gen[0][enc["input_ids"].shape[1] :]
        texte_gen = tokenizer.decode(nouveaux, skip_special_tokens=True).strip()
        ok = len(texte_gen) >= 8 and not all(ch == texte_gen[0] for ch in texte_gen)
        if not ok:
            tous_non_vides = False
        sorties.append(
            {
                "id": item["id"],
                "langue": item["langue"],
                "nb_tokens_generes": int(nouveaux.shape[0]),
                "extrait_reponse": texte_gen[:220],
                "coherent": ok,
            }
        )

    duree = round(time.perf_counter() - t0, 2)
    del model
    liberer_memoire_gpu()
    return {
        "ok": tous_non_vides,
        "backend": backend_utilise,
        "temps_gen_sanity_sec": duree,
        "exemples": sorties,
    }


# ==============================================================================
# 5. Projections Kaggle (smart27 vs full60) & rapport Markdown
# ==============================================================================


def calculer_projections_kaggle(
    resultats_configs: Sequence[Mapping[str, Any]],
    temps_fp16_eval_sec: float = 120.0,
    frais_eval_finale_h: float = 1.5,
) -> Dict[str, Any]:
    """Calcule les projections reelles (heures GPU, sessions Kaggle, quota, disque)
    pour `smart27` (27 configs) vs `full60` (60 configs) a partir des chronos mesures."""
    reussis = [r for r in resultats_configs if r.get("statut") == "termine" and r.get("temps_total_sec")]
    echecs = [r for r in resultats_configs if r.get("statut") != "termine"]

    if not reussis:
        return {
            "calculable": False,
            "raison": "Aucune configuration terminee avec succes pour calculer une projection.",
            "nb_echecs": len(echecs),
        }

    temps_sec = [float(r["temps_total_sec"]) for r in reussis]
    tailles_disque = [float(r.get("taille_disque_go") or estimer_taille_modele_go(int(r["group_size"]))) for r in reussis]

    t_min_sec = min(temps_sec)
    t_max_sec = max(temps_sec)
    t_moy_sec = sum(temps_sec) / len(temps_sec)
    taille_ckpt_moy_go = round(sum(tailles_disque) / len(tailles_disque), 2)
    disque_4_gagnants_go = round(taille_ckpt_moy_go * 4.0, 2)

    def _projeter(nb_configs: int) -> Dict[str, Any]:
        # Inclut : baseline FP16 + nb_configs + refabrication 4 gagnants + eval finale (test PPL/pass@1/vLLM)
        heures_balayage_min = (nb_configs * t_min_sec) / 3600.0
        heures_balayage_moy = (nb_configs * t_moy_sec) / 3600.0
        heures_balayage_max = (nb_configs * t_max_sec) / 3600.0
        heures_4_gagnants = (4 * t_moy_sec) / 3600.0
        heures_fp16 = temps_fp16_eval_sec / 3600.0

        total_min_h = round(heures_balayage_min + heures_4_gagnants + heures_fp16 + frais_eval_finale_h, 2)
        total_moy_h = round(heures_balayage_moy + heures_4_gagnants + heures_fp16 + frais_eval_finale_h, 2)
        total_max_h = round(heures_balayage_max + heures_4_gagnants + heures_fp16 + frais_eval_finale_h, 2)

        sessions_moy = max(1, math.ceil(total_moy_h / KAGGLE_SESSION_SAFE_H))
        sessions_max = max(1, math.ceil(total_max_h / KAGGLE_SESSION_SAFE_H))
        pct_quota_1_compte = round((total_moy_h / KAGGLE_WEEKLY_QUOTA_H) * 100.0, 1)
        pct_quota_2_comptes = round((total_moy_h / (2.0 * KAGGLE_WEEKLY_QUOTA_H)) * 100.0, 1)

        return {
            "nb_configs": nb_configs,
            "heures_balayage_moy": round(heures_balayage_moy, 2),
            "heures_total_min": total_min_h,
            "heures_total_moy": total_moy_h,
            "heures_total_max": total_max_h,
            "sessions_kaggle_10h30_moy": sessions_moy,
            "sessions_kaggle_10h30_max": sessions_max,
            "pct_quota_hebdo_1_compte": pct_quota_1_compte,
            "pct_quota_hebdo_2_comptes": pct_quota_2_comptes,
            "tient_sur_1_compte_hebdo": total_max_h <= KAGGLE_WEEKLY_QUOTA_H,
        }

    proj_27 = _projeter(27)
    proj_60 = _projeter(60)

    # Verification specifique de la borne lourde (desc_act=True, sym=False, gs=32)
    pire_cas_echec = any(
        r.get("desc_act") is True and r.get("sym") is False and r.get("statut") != "termine"
        for r in resultats_configs
    )

    if pire_cas_echec:
        verdict = "SMART27_OU_SYMT_RECOMMANDE"
        explication = (
            "La configuration lourde (desc_act=True, sym=False, group_size=32) a echoue sur Kaggle T4. "
            "Privilege une grille reduite centree sur sym=True / compatibilite vLLM."
        )
    elif proj_60["heures_total_moy"] <= 15.0:
        verdict = "FULL60_FAISABLE_CONFORTABLE"
        explication = (
            f"60 configs projetees a ~{proj_60['heures_total_moy']} h GPU ({proj_60['sessions_kaggle_10h30_moy']} sessions Kaggle, "
            f"{proj_60['pct_quota_hebdo_1_compte']}% du quota 1 compte). Faisable confortablement avec upload HF des 4 gagnants."
        )
    elif proj_60["heures_total_moy"] <= 24.0:
        verdict = "SMART27_RECOMMANDE_OU_FULL60_2_COMPTES"
        explication = (
            f"60 configs projetees a ~{proj_60['heures_total_moy']} h GPU ({proj_60['pct_quota_hebdo_1_compte']}% du quota 1 compte) "
            f"vs {proj_27['heures_total_moy']} h pour smart27 ({proj_27['pct_quota_hebdo_1_compte']}%). "
            "Recommandation : smart27 sur 1 compte Kaggle, ou full60 en 4 lots repartis sur 2 comptes Kaggle."
        )
    else:
        verdict = "SMART27_FORTEMENT_RECOMMANDE"
        explication = (
            f"60 configs projetees a ~{proj_60['heures_total_moy']} h GPU (depasse ou sature le quota hebdomadaire 30 h). "
            f"Le profil smart27 (~{proj_27['heures_total_moy']} h GPU, {proj_27['sessions_kaggle_10h30_moy']} sessions) est beaucoup plus sur."
        )

    return {
        "calculable": True,
        "nb_configs_reussies": len(reussis),
        "nb_configs_echecs": len(echecs),
        "temps_par_config_sec": {
            "min": round(t_min_sec, 1),
            "moy": round(t_moy_sec, 1),
            "max": round(t_max_sec, 1),
        },
        "temps_par_config_min": {
            "min": round(t_min_sec / 60.0, 2),
            "moy": round(t_moy_sec / 60.0, 2),
            "max": round(t_max_sec / 60.0, 2),
        },
        "disque": {
            "taille_moy_checkpoint_go": taille_ckpt_moy_go,
            "taille_4_gagnants_go": disque_4_gagnants_go,
            "limite_kaggle_working_go": KAGGLE_WORKING_MAX_GO,
            "depasse_kaggle_working_20go": disque_4_gagnants_go > KAGGLE_WORKING_MAX_GO,
        },
        "projection_smart27": proj_27,
        "projection_full60": proj_60,
        "verdict_automatique": verdict,
        "explication": explication,
    }


def generer_rapport_smoke_markdown(
    etat: Mapping[str, Any],
    output_md_path: Optional[Union[str, Path]] = None,
) -> str:
    """Genere un bilan Markdown lisible du smoke test et des projections Kaggle."""
    gpu = etat.get("environnement_gpu", {})
    fp16 = etat.get("reference_fp16") or {}
    proj = etat.get("projections_kaggle") or {}
    reprise = etat.get("test_reprise") or {}
    splits = etat.get("splits_manifest") or {}

    lignes = [
        f"# Smoke Test GPTQ Kaggle — Run `{etat.get('run_id', 'N/A')}`",
        "",
        f"- **Date (UTC)** : `{etat.get('timestamp_utc', 'N/A')}`",
        f"- **Modèle source** : `{etat.get('model_in', 'N/A')}`",
        f"- **GPU détecté** : `{gpu.get('nb_gpus', 0)}x` — `{gpu.get('gpus', [])}` (VRAM totale: `{gpu.get('vram_totale_go', 0)} Go`)",
        f"- **Disque initial** : `/working` libre = `{etat.get('disque_initial', {}).get('working', {}).get('libre_go', '?')} Go` | `/tmp` libre = `{etat.get('disque_initial', {}).get('tmp', {}).get('libre_go', '?')} Go`",
        f"- **Splits 3-voies disjoints (SHA-256)** : Calib pool=`{splits.get('nb_pool_calibration', '?')}` | Val=`{splits.get('validation', {}).get('nb_textes_total', '?')}` textes (`{splits.get('validation', {}).get('nb_tokens_total', '?')}` tokens) | Test=`{splits.get('test', {}).get('nb_textes_total', '?')}` textes (`{splits.get('test', {}).get('nb_tokens_total', '?')}` tokens)",
        "",
        "## 1. Résultats du Smoke Test (Baseline FP16 + 2 bornes GPTQ)",
        "",
        "| Config ID | Role | `desc_act` | `sym` | Calib | `group_size` | Statut | Quantif (min) | Éval PPL (min) | Total (min) | Pic VRAM (Go) | Disque (Go) | PPL Val | Δ PPL (%) | Marlin | Gen OK |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    if fp16:
        lignes.append(
            f"| **FP16 (Ref)** | baseline | — | — | — | — | `termine` | — | "
            f"{round(float(fp16.get('temps_eval_sec', 0.0)) / 60.0, 2)} | "
            f"{round(float(fp16.get('temps_eval_sec', 0.0)) / 60.0, 2)} | "
            f"{fp16.get('vram_pic_go', '—')} | {fp16.get('taille_disque_go') or '—'} | "
            f"**{fp16.get('perplexite', '—')}** | 0.00% | — | — |"
        )

    for r in etat.get("configurations", []):
        tq = round(float(r.get("temps_quantif_sec") or 0.0) / 60.0, 2)
        te = round(float(r.get("temps_eval_val_sec") or 0.0) / 60.0, 2)
        tt = round(float(r.get("temps_total_sec") or 0.0) / 60.0, 2)
        dpct = r.get("delta_ppl_pct")
        dpct_txt = f"{dpct:+.2f}%" if isinstance(dpct, (int, float)) else "—"
        gen_ok = (r.get("sanity_generation") or {}).get("ok")
        gen_txt = "OUI" if gen_ok is True else ("NON" if gen_ok is False else "—")
        lignes.append(
            f"| `{r.get('config_id')}` | {r.get('role', '—')} | `{r.get('desc_act')}` | `{r.get('sym')}` | "
            f"{r.get('n_calibration')} | `{r.get('group_size')}` | `{r.get('statut')}` | "
            f"{tq} | {te} | **{tt}** | {r.get('pic_vram_quantif_go', '—')} | "
            f"{r.get('taille_disque_go', '—')} | {r.get('perplexite', '—')} | {dpct_txt} | "
            f"`{r.get('compatible_marlin')}` | {gen_txt} |"
        )

    lignes.extend(
        [
            "",
            "## 2. Vérification de la reprise incrémentale (`resume`)",
            f"- **Statut** : `{'OK' if reprise.get('ok') else 'NON TESTE / ECHEC'}` — "
            f"`{reprise.get('nb_ignorees', 0)}` configs déjà terminées ignorées en `{reprise.get('duree_sec', 0.0)} s`.",
            "",
            "## 3. Projection Kaggle (`smart27` vs `full60`)",
        ]
    )

    if proj.get("calculable"):
        p27 = proj["projection_smart27"]
        p60 = proj["projection_full60"]
        dk = proj["disque"]
        lignes.extend(
            [
                f"- **Chrono mesuré / config** : min = `{proj['temps_par_config_min']['min']} min`, "
                f"moy = `{proj['temps_par_config_min']['moy']} min`, max = `{proj['temps_par_config_min']['max']} min`",
                f"- **Disque 4 gagnants simultanés** : `~{dk['taille_4_gagnants_go']} Go` vs limite `/kaggle/working` = `{dk['limite_kaggle_working_go']} Go` "
                f"→ **{'DEPASSE 20 Go (export HF/Dataset obligatoire)' if dk['depasse_kaggle_working_20go'] else 'OK'}**",
                "",
                "| Scénario | Configs | Total GPU (min / moy / max) | Sessions Kaggle (≤10h30) | % Quota 1 compte (30h) | % Quota 2 comptes (60h) |",
                "| :--- | :---: | :---: | :---: | :---: | :---: |",
                f"| **`smart27`** | 27 | {p27['heures_total_min']} h / **{p27['heures_total_moy']} h** / {p27['heures_total_max']} h | {p27['sessions_kaggle_10h30_moy']} – {p27['sessions_kaggle_10h30_max']} | {p27['pct_quota_hebdo_1_compte']}% | {p27['pct_quota_hebdo_2_comptes']}% |",
                f"| **`full60`** | 60 | {p60['heures_total_min']} h / **{p60['heures_total_moy']} h** / {p60['heures_total_max']} h | {p60['sessions_kaggle_10h30_moy']} – {p60['sessions_kaggle_10h30_max']} | {p60['pct_quota_hebdo_1_compte']}% | {p60['pct_quota_hebdo_2_comptes']}% |",
                "",
                f"> **Verdict automatique : `{proj['verdict_automatique']}`** — {proj['explication']}",
            ]
        )
    else:
        lignes.append(f"- Projection non calculable : `{proj.get('raison', 'inconnu')}`")

    contenu = "\n".join(lignes) + "\n"
    if output_md_path is not None:
        cible = Path(output_md_path)
        cible.parent.mkdir(parents=True, exist_ok=True)
        tmp_md = cible.with_name(cible.name + ".tmp")
        tmp_md.write_text(contenu, encoding="utf-8")
        os.replace(str(tmp_md), str(cible))
    return contenu


# ==============================================================================
# 6. Runner principal incremental + atomique + reprise
# ==============================================================================


def executer_grille_incrementale(
    model_in: str,
    jeux_calibration: Mapping[int, Sequence[Any]],
    val_corpus: Mapping[str, Sequence[str]],
    configs: Sequence[Mapping[str, Any]],
    ref_fp16: Dict[str, Any],
    json_path: Union[str, Path],
    md_path: Union[str, Path],
    tmp_root: Union[str, Path],
    run_id: str,
    seed: int = 42,
    splits_manifest: Optional[Dict[str, Any]] = None,
    hf_token: Optional[str] = None,
    max_length_eval: int = 2048,
    stride_eval: int = 512,
    cleanup_models: bool = True,
    executer_sanity_gen: bool = True,
    reessayer_echecs: bool = False,
    # Hooks d'injection pour tests unitaires pytest sans GPU
    quantize_fn: Callable[..., Dict[str, Any]] = quantifier_modele_gptq,
    eval_gptq_fn: Callable[..., Dict[str, Any]] = evaluer_modele_gptq,
    sanity_gen_fn: Callable[..., Dict[str, Any]] = executer_sanity_generation,
) -> Tuple[Dict[str, Any], Dict[str, int]]:
    """Execute une grille de configurations GPTQ avec ecriture atomique apres chaque run et reprise."""
    tmp_dir = Path(tmp_root)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    work_dir = Path(json_path).parent
    work_dir.mkdir(parents=True, exist_ok=True)

    etat = charger_etat_experiences(json_path)
    if etat is None:
        etat = {
            "run_id": run_id,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "model_in": str(model_in),
            "seed": int(seed),
            "environnement_gpu": detecter_environnement_gpu(),
            "disque_initial": {
                "working": mesurer_disque_libre_go(work_dir),
                "tmp": mesurer_disque_libre_go(tmp_dir),
            },
            "splits_manifest": splits_manifest or {},
            "reference_fp16": ref_fp16,
            "configurations": [],
            "test_reprise": {},
            "projections_kaggle": {},
        }
        sauvegarder_json_atomique(etat, json_path)

    existants_par_id: Dict[str, int] = {
        str(item["config_id"]): idx for idx, item in enumerate(etat.get("configurations", []))
    }

    compteurs = {"executees": 0, "ignorees_reprise": 0, "echecs": 0}

    for cfg in configs:
        cid = str(cfg["config_id"])
        fp = empreinte_parametres_config(cfg, model_in=model_in, seed=seed)

        if cid in existants_par_id:
            precedent = etat["configurations"][existants_par_id[cid]]
            if precedent.get("statut") == "termine" and precedent.get("param_fingerprint") == fp:
                logger.info("[RESUME] Configuration %s deja terminee -> ignoree.", cid)
                compteurs["ignorees_reprise"] += 1
                continue
            if precedent.get("statut") == "echec" and not reessayer_echecs:
                logger.info("[RESUME] Configuration %s deja en echec (reessayer_echecs=False) -> ignoree.", cid)
                compteurs["ignorees_reprise"] += 1
                continue

        n_calib = int(cfg["n_calibration"])
        if n_calib not in jeux_calibration:
            raise KeyError(f"Jeu de calibration n={n_calib} absent de jeux_calibration ({list(jeux_calibration.keys())}).")

        run_ckpt_dir = tmp_dir / cid
        if run_ckpt_dir.exists():
            shutil.rmtree(run_ckpt_dir, ignore_errors=True)

        t_cfg0 = time.perf_counter()
        compat = verifier_compatibilite_vllm(
            group_size=int(cfg["group_size"]),
            bits=int(cfg.get("bits", 4)),
            desc_act=bool(cfg["desc_act"]),
            sym=bool(cfg["sym"]),
        )
        enregistrement: Dict[str, Any] = {
            "config_id": cid,
            "role": cfg.get("role", "standard"),
            "param_fingerprint": fp,
            "model_in": str(model_in),
            "seed": int(seed),
            "bits": int(cfg.get("bits", 4)),
            "desc_act": bool(cfg["desc_act"]),
            "sym": bool(cfg["sym"]),
            "n_calibration": n_calib,
            "group_size": int(cfg["group_size"]),
            "compatible_vllm": compat["compatible_vllm"],
            "compatible_marlin": compat["compatible_marlin"],
            "notes_compatibilite": compat["notes"],
            "statut": "en_cours",
            "erreur": None,
            "checkpoint_conserve": not cleanup_models,
            "checkpoint_path": None if cleanup_models else str(run_ckpt_dir),
            "horodatage_utc": datetime.now(timezone.utc).isoformat(),
        }

        try:
            meta_q = quantize_fn(
                model_in=model_in,
                calibration_dataset=jeux_calibration[n_calib],
                output_dir=run_ckpt_dir,
                bits=int(cfg.get("bits", 4)),
                group_size=int(cfg["group_size"]),
                desc_act=bool(cfg["desc_act"]),
                sym=bool(cfg["sym"]),
                hf_token=hf_token,
            )

            eval_q = eval_gptq_fn(
                model_gptq_dir=run_ckpt_dir,
                eval_source=val_corpus,
                group_size=int(cfg["group_size"]),
                n_calibration=n_calib,
                max_length=max_length_eval,
                stride=stride_eval,
            )

            comp = comparer_resultats(ref_fp16, [eval_q])["resultats_gptq"][0]

            # Calcul du delta PPL par categorie par rapport a FP16
            par_cat_detail: Dict[str, Any] = {}
            ref_cats = ref_fp16.get("par_categorie") or {}
            for cat, cat_m in (eval_q.get("par_categorie") or {}).items():
                ppl_c = float(cat_m["perplexite"])
                ref_c = ref_cats.get(cat, {}).get("perplexite")
                delta_c = round(((ppl_c - float(ref_c)) / float(ref_c)) * 100.0, 2) if ref_c else None
                par_cat_detail[cat] = {
                    "perplexite": ppl_c,
                    "nb_tokens_evalues": cat_m.get("nb_tokens_evalues"),
                    "delta_ppl_pct": delta_c,
                }

            sanity_res: Optional[Dict[str, Any]] = None
            if executer_sanity_gen:
                try:
                    sanity_res = sanity_gen_fn(run_ckpt_dir)
                except Exception as exc_gen:
                    sanity_res = {
                        "ok": False,
                        "erreur": f"{type(exc_gen).__name__}: {exc_gen}",
                        "temps_gen_sanity_sec": 0.0,
                        "exemples": [],
                    }

            temps_total_sec = round(time.perf_counter() - t_cfg0, 2)
            enregistrement.update(
                {
                    "statut": "termine",
                    "temps_quantif_sec": meta_q.get("temps_quantif_sec"),
                    "temps_eval_val_sec": eval_q.get("temps_eval_sec"),
                    "temps_gen_sanity_sec": (sanity_res or {}).get("temps_gen_sanity_sec", 0.0),
                    "temps_total_sec": temps_total_sec,
                    "pic_vram_quantif_go": meta_q.get("pic_vram_quantif_go"),
                    "vram_allouee_eval_go": eval_q.get("vram_allouee_go"),
                    "vram_pic_eval_go": eval_q.get("vram_pic_go"),
                    "taille_disque_go": meta_q.get("taille_disque_go") or eval_q.get("taille_disque_go"),
                    "taille_theorique_go": meta_q.get("taille_theorique_go"),
                    "perplexite": comp["perplexite"],
                    "ppl_fp16_ref": comp["ppl_fp16_ref"],
                    "delta_ppl": comp["delta_ppl"],
                    "delta_ppl_pct": comp["delta_ppl_pct"],
                    "verdict": comp["verdict"],
                    "par_categorie": par_cat_detail,
                    "sanity_generation": sanity_res,
                }
            )
            compteurs["executees"] += 1
        except Exception as exc:
            temps_total_sec = round(time.perf_counter() - t_cfg0, 2)
            enregistrement.update(
                {
                    "statut": "echec",
                    "temps_total_sec": temps_total_sec,
                    "erreur": f"{type(exc).__name__}: {exc}",
                    "traceback_court": traceback.format_exc()[-1200:],
                }
            )
            compteurs["echecs"] += 1
            logger.exception("Echec sur %s : %s", cid, exc)
        finally:
            if cleanup_models and run_ckpt_dir.exists():
                shutil.rmtree(run_ckpt_dir, ignore_errors=True)
            liberer_memoire_gpu()
            enregistrement["disque_apres_nettoyage"] = {
                "working_libre_go": mesurer_disque_libre_go(work_dir)["libre_go"],
                "tmp_libre_go": mesurer_disque_libre_go(tmp_dir)["libre_go"],
            }

        if cid in existants_par_id:
            etat["configurations"][existants_par_id[cid]] = enregistrement
        else:
            existants_par_id[cid] = len(etat["configurations"])
            etat["configurations"].append(enregistrement)

        # Mise a jour immediate (ecriture atomique JSON + Markdown)
        etat["projections_kaggle"] = calculer_projections_kaggle(
            etat["configurations"],
            temps_fp16_eval_sec=float(ref_fp16.get("temps_eval_sec") or 120.0),
        )
        sauvegarder_json_atomique(etat, json_path)
        generer_rapport_smoke_markdown(etat, md_path)

    return etat, compteurs


def executer_smoke_test_complet(
    depot_dir: Union[str, Path],
    model_in: str = MODEL_IN,
    work_dir: Union[str, Path] = Path("./outputs"),
    tmp_dir: Union[str, Path] = Path("./tmp_smoke"),
    run_id: Optional[str] = None,
    seed: int = 42,
    max_seq_len: int = 1024,
    max_length_eval: int = 2048,
    stride_eval: int = 512,
    val_ratio: float = 0.16,
    test_ratio: float = 0.16,
    hf_token: Optional[str] = None,
    executer_sanity_gen: bool = True,
) -> Dict[str, Any]:
    """Point d'entree haut niveau du Smoke Test Kaggle (2 configs extremales + test de reprise)."""
    from transformers import AutoTokenizer

    rid = run_id or datetime.now(timezone.utc).strftime("smoke_%Y%m%d_%H%M%S")
    run_work_dir = Path(work_dir) / rid
    run_tmp_dir = Path(tmp_dir) / rid
    run_work_dir.mkdir(parents=True, exist_ok=True)
    run_tmp_dir.mkdir(parents=True, exist_ok=True)

    json_path = run_work_dir / "smoke_test_report.json"
    md_path = run_work_dir / "smoke_test_report.md"

    tokenizer = AutoTokenizer.from_pretrained(
        model_in,
        trust_remote_code=True,
        token=hf_token or None,
    )

    jeux_calib, val_corpus, _test_corpus, manifest = preparer_splits_3_voies(
        source=depot_dir,
        tailles_calibration=CALIBRATION_SIZES,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        tokenizer=tokenizer,
        max_seq_len=max_seq_len,
        seed=seed,
        masquer_secrets_actif=True,
        save_dir=run_work_dir / "splits_3voies",
    )

    # Reutilisation de la baseline FP16 si reprise d'un run existant
    etat_existant = charger_etat_experiences(json_path)
    if etat_existant and etat_existant.get("reference_fp16"):
        ref_fp16 = etat_existant["reference_fp16"]
    else:
        ref_fp16 = evaluer_modele_fp16(
            model_in=model_in,
            eval_source=val_corpus,
            max_length=max_length_eval,
            stride=stride_eval,
            hf_token=hf_token,
        )

    configs_smoke = construire_grille_configs(profil="smoke", tailles_calibration=CALIBRATION_SIZES)

    etat, _ = executer_grille_incrementale(
        model_in=model_in,
        jeux_calibration=jeux_calib,
        val_corpus=val_corpus,
        configs=configs_smoke,
        ref_fp16=ref_fp16,
        json_path=json_path,
        md_path=md_path,
        tmp_root=run_tmp_dir,
        run_id=rid,
        seed=seed,
        splits_manifest=manifest,
        hf_token=hf_token,
        max_length_eval=max_length_eval,
        stride_eval=stride_eval,
        cleanup_models=True,
        executer_sanity_gen=executer_sanity_gen,
    )

    # Verification automatique du mecanisme de reprise (`resume`)
    t_res0 = time.perf_counter()
    etat, stats_reprise = executer_grille_incrementale(
        model_in=model_in,
        jeux_calibration=jeux_calib,
        val_corpus=val_corpus,
        configs=configs_smoke,
        ref_fp16=ref_fp16,
        json_path=json_path,
        md_path=md_path,
        tmp_root=run_tmp_dir,
        run_id=rid,
        seed=seed,
        splits_manifest=manifest,
        hf_token=hf_token,
        max_length_eval=max_length_eval,
        stride_eval=stride_eval,
        cleanup_models=True,
        executer_sanity_gen=executer_sanity_gen,
    )
    duree_reprise = round(time.perf_counter() - t_res0, 3)
    etat["test_reprise"] = {
        "ok": stats_reprise["executees"] == 0 and stats_reprise["ignorees_reprise"] == len(configs_smoke),
        "nb_ignorees": stats_reprise["ignorees_reprise"],
        "nb_reexecutees": stats_reprise["executees"],
        "duree_sec": duree_reprise,
    }
    sauvegarder_json_atomique(etat, json_path)
    generer_rapport_smoke_markdown(etat, md_path)
    return etat
