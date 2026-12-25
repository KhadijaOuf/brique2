"""Brique 2 (Etudiant 2.1) — Quantification INT4 MANUELLE par GPTQ (Kaggle & Colab).

Regle imperative du projet ILIACode :
La quantification INT4 doit etre realisee MANUELLEMENT par GPTQ (`gptqmodel`) calibree
sur nos donnees internes (pas de modele AWQ pre-quantifie Hugging Face).

Fonctionnalites implementees :
1. Swap en 1 ligne via `MODEL_IN` (Qwen2.5-Coder-7B-Instruct -> moteur_darija/).
2. Test comparatif des tailles de calibration : 128, 192, 256 extraits.
3. Test comparatif des `group_size` des poids : `-1` (toute la ligne / per-channel),
   `256`, `128`, `64`, `32` jusqu'a determiner le `group_size` optimal (compromis
   perplexite / VRAM / compatibilite vLLM + LoRA).
4. Gestion memoire et disque adaptee a Kaggle (nettoyage GPU CUDA + stockage temporaire
   dans `/kaggle/tmp` pour ne pas saturer les 20 Go de `/kaggle/working`).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from brique2_serving.calibration_data import (
    CALIBRATION_SIZES,
    DEFAULT_CALIBRATION_DIR,
    DEFAULT_EVAL_DATASETS_DIR,
    PreprocessFn,
    SourceType,
    _est_dossier_splits_figes,
    construire_jeux_calibration,
    preparer_donnees_calibration,
    preparer_splits_calibration_et_eval,
    verifier_disjonction_calibration_eval,
    verifier_integrite_splits_calibration,
)
from brique2_serving.compare_perplexity import (
    EvalSourceType,
    comparer_resultats,
    evaluer_modele_fp16,
    evaluer_modele_gptq,
    generer_rapport_markdown,
    liberer_memoire_gpu,
    mesurer_taille_disque_go,
    mesurer_vram_go,
    reinitialiser_pic_vram,
    sauvegarder_rapport_json,
)
try:
    from shared.config import HF_TOKEN, TMP_DIR, WORK_DIR
except ImportError:
    HF_TOKEN = os.getenv("HF_TOKEN", "")
    WORK_DIR = Path("/kaggle/working") if Path("/kaggle/working").exists() else (Path(__file__).resolve().parent / "outputs")
    TMP_DIR = Path("/kaggle/tmp") if Path("/kaggle/tmp").exists() else (Path(__file__).resolve().parent / "tmp_experiments")

logger = logging.getLogger(__name__)

# ==============================================================================
# LE SWAP EN 1 LIGNE (Guide Brique 2 — Section 4)
# ==============================================================================
# AVANT (Jours 1 a 13, modele de base public) :
MODEL_IN = "Qwen/Qwen2.5-Coder-7B-Instruct"

# APRES (Swap des que B1 livre moteur_darija/ sur HF Prive ou Kaggle Dataset) :
# MODEL_IN = "votre-user/iliacode-moteur-darija"   # 1 seule ligne a changer !
# ==============================================================================

GROUP_SIZES_DEFAUT: Tuple[int, ...] = (-1, 256, 128, 64, 32)
GROUP_SIZES_VLLM_MARLIN: Tuple[int, ...] = (-1, 32, 64, 128)


def detecter_environnement_gpu() -> Dict[str, Any]:
    """Inspecte le GPU disponible (ex: Kaggle T4 x2 CC 7.5, P100 CC 6.0, Colab L4 CC 8.9)."""
    info: Dict[str, Any] = {
        "cuda_available": False,
        "nb_gpus": 0,
        "gpus": [],
        "vram_totale_go": 0.0,
        "supports_bf16": False,
        "supports_marlin": False,
        "recommended_dtype": "float16",
    }
    try:
        import torch

        if not torch.cuda.is_available():
            return info

        nb_gpus = torch.cuda.device_count()
        gpus = []
        vram_totale = 0.0
        min_cc = (99, 99)
        for idx in range(nb_gpus):
            props = torch.cuda.get_device_properties(idx)
            cc = (props.major, props.minor)
            min_cc = min(min_cc, cc)
            vram_go = round(props.total_memory / 1e9, 2)
            vram_totale += vram_go
            gpus.append(
                {
                    "index": idx,
                    "nom": props.name,
                    "vram_go": vram_go,
                    "compute_capability": f"{props.major}.{props.minor}",
                }
            )

        supports_ampere_plus = min_cc >= (8, 0)
        info.update(
            {
                "cuda_available": True,
                "nb_gpus": nb_gpus,
                "gpus": gpus,
                "vram_totale_go": round(vram_totale, 2),
                "supports_bf16": supports_ampere_plus,
                "supports_marlin": supports_ampere_plus,
                "recommended_dtype": "float16",  # Toujours sur sur T4 (CC 7.5) ET L4 (CC 8.9)
            }
        )
    except ImportError:
        pass
    return info


def libelle_group_size(group_size: int) -> str:
    """Retourne un libelle lisible pour `group_size` (-1 = toute la ligne / per-channel)."""
    if group_size == -1:
        return "toute_la_ligne (-1)"
    return f"{group_size} poids"


def verifier_compatibilite_vllm(
    group_size: int,
    bits: int = 4,
    desc_act: bool = False,
    sym: bool = True,
) -> Dict[str, Any]:
    """Verifie la compatibilite d'une configuration GPTQ avec vLLM + `--enable-lora`."""
    compatible_vllm = bits == 4 and (group_size == -1 or (group_size > 0 and group_size % 32 == 0))
    compatible_marlin = (
        bits == 4
        and sym is True
        and desc_act is False
        and group_size in GROUP_SIZES_VLLM_MARLIN
    )
    notes: List[str] = []
    if desc_act:
        notes.append("desc_act=True ralentit vLLM et peut poser probleme avec certains kernels.")
    if not sym:
        notes.append("sym=False desactive l'acceleration Marlin dans vLLM.")
    if group_size not in GROUP_SIZES_VLLM_MARLIN:
        notes.append(
            f"group_size={group_size} fonctionne avec gptqmodel/ExLlama mais n'est pas "
            f"supporte par le kernel rapide Marlin (supporte {GROUP_SIZES_VLLM_MARLIN})."
        )
    return {
        "compatible_vllm": compatible_vllm,
        "compatible_marlin": compatible_marlin,
        "notes": notes,
    }


def estimer_taille_modele_go(
    group_size: int,
    bits: int = 4,
    n_linear_params: float = 6.53e9,
    n_embed_params: float = 1.09e9,
) -> float:
    """Estime la taille VRAM theorique (Go base 10) de Qwen2.5-Coder-7B selon `group_size`.

    Reprend exactement les formules du document `Calculs_Detailles_Tokens_KV_Cache_Dimensionnement_L4.pdf` :
    - Tables d'embedding E + sortie U en FP16 : 1,09 Md x 2 o ≈ 2,18 Go
    - Matrices lineaires (6,53 Mds de poids) :
      * poids INT4 = 0,50 octet/poids
      * facteurs d'echelle FP16 (2 o) + zero_point INT4 (0,5 o) par groupe de `group_size` poids
    """
    if bits not in (4, 8):
        raise ValueError(f"bits doit etre 4 ou 8, recu : {bits}")
    if group_size != -1 and group_size <= 0:
        raise ValueError(f"group_size invalide : {group_size}")

    octets_par_poids = bits / 8.0
    if group_size > 0:
        # 2 octets (scale FP16) + bits/8 (zero_point) partages sur `group_size` poids
        octets_par_poids += (2.0 + bits / 8.0) / float(group_size)
    else:
        # Per-channel (-1) : 1 scale par ligne de d=3584 -> surcout quasi nul (~0.0007 o/poids)
        octets_par_poids += (2.0 + bits / 8.0) / 3584.0

    taille_lineaires_go = (n_linear_params * octets_par_poids) / 1e9
    taille_embeds_go = (n_embed_params * 2.0) / 1e9
    return round(taille_lineaires_go + taille_embeds_go, 2)


def creer_config_gptq(
    bits: int = 4,
    group_size: int = 128,
    desc_act: bool = False,
    sym: bool = True,
    true_sequential: bool = True,
    damp_percent: float = 0.01,
) -> Any:
    """Cree un objet `QuantizeConfig` compatible `gptqmodel` (ou `AutoGPTQ` en repli)."""
    if bits != 4:
        raise ValueError("Le projet ILIACode impose une quantification GPTQ 4 bits (bits=4).")
    if group_size != -1 and (group_size <= 0 or group_size % 16 != 0):
        raise ValueError(
            f"group_size={group_size} invalide. Utiliser -1 (toute la ligne) ou un multiple de 16 (32, 64, 128, 256)."
        )

    try:
        from gptqmodel import QuantizeConfig  # type: ignore

        return QuantizeConfig(
            bits=bits,
            group_size=group_size,
            desc_act=desc_act,
            sym=sym,
            true_sequential=true_sequential,
            damp_percent=damp_percent,
        )
    except ImportError:
        from auto_gptq import BaseQuantizeConfig  # type: ignore

        return BaseQuantizeConfig(
            bits=bits,
            group_size=group_size,
            desc_act=desc_act,
            sym=sym,
            true_sequential=true_sequential,
            damp_percent=damp_percent,
        )


def quantifier_modele_gptq(
    model_in: str,
    calibration_dataset: Sequence[Any],
    output_dir: Union[str, Path],
    bits: int = 4,
    group_size: int = 128,
    desc_act: bool = False,
    sym: bool = True,
    true_sequential: bool = True,
    damp_percent: float = 0.01,
    batch_size: int = 1,
    hf_token: Optional[str] = None,
) -> Dict[str, Any]:
    """Applique la quantification INT4 MANUELLE GPTQ et sauvegarde le modele compresse.

    Parametres
    ----------
    model_in:
        Identifiant HF ou chemin local du modele FP16 (`Qwen/Qwen2.5-Coder-7B-Instruct`
        puis `moteur_darija/` apres le Swap B1).
    calibration_dataset:
        Liste d'extraits nettoyes (textes ou dictionnaires tokenises issus de `calibration_data.py`).
    output_dir:
        Dossier de sauvegarde du modele quantifie (ex: `/kaggle/working/moteur_darija_gptq`).
    group_size:
        Taille des groupes de poids : `-1` (toute la ligne), `256`, `128`, `64`, `32`.
    """
    if not calibration_dataset:
        raise ValueError("calibration_dataset est vide : impossible de calibrer GPTQ.")

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    token = hf_token or HF_TOKEN or None

    liberer_memoire_gpu()
    reinitialiser_pic_vram()
    quant_config = creer_config_gptq(
        bits=bits,
        group_size=group_size,
        desc_act=desc_act,
        sym=sym,
        true_sequential=true_sequential,
        damp_percent=damp_percent,
    )
    compat = verifier_compatibilite_vllm(group_size=group_size, bits=bits, desc_act=desc_act, sym=sym)

    t0 = time.perf_counter()
    logger.info(
        "Demarrage quantification GPTQ : model=%s | bits=%d | group_size=%s | n_calib=%d",
        model_in,
        bits,
        libelle_group_size(group_size),
        len(calibration_dataset),
    )

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_in, trust_remote_code=True, token=token)

    try:
        import gptqmodel  # type: ignore
        from gptqmodel import GPTQModel  # type: ignore

        # GPTQModel 7.x transmet les kwargs inconnus (dont `token=None`) au constructeur
        # du modele natif (`Qwen2ForCausalLM.__init__`). On passe donc le jeton via HF_TOKEN.
        ancien_hf_token = os.environ.get("HF_TOKEN")
        if token:
            os.environ["HF_TOKEN"] = str(token)
        try:
            model = GPTQModel.load(
                model_in,
                quantize_config=quant_config,
                trust_remote_code=True,
            )
        finally:
            if token:
                if ancien_hf_token is None:
                    os.environ.pop("HF_TOKEN", None)
                else:
                    os.environ["HF_TOKEN"] = ancien_hf_token

        calibration_config_cls = getattr(gptqmodel, "CalibrationConfig", None)
        if calibration_config_cls is not None:
            model.quantize(
                calibration_config_cls(
                    dataset=list(calibration_dataset),
                    batch_size=batch_size,
                )
            )
        else:
            model.quantize(list(calibration_dataset), batch_size=batch_size)
        model.save(str(out_path))
        tokenizer.save_pretrained(str(out_path))
    except ImportError:
        from auto_gptq import AutoGPTQForCausalLM  # type: ignore

        model = AutoGPTQForCausalLM.from_pretrained(
            model_in,
            quantize_config=quant_config,
            trust_remote_code=True,
            use_auth_token=token,
        )
        model.quantize(list(calibration_dataset), batch_size=batch_size)
        model.save_quantized(str(out_path), use_safetensors=True)
        tokenizer.save_pretrained(str(out_path))

    duree_sec = round(time.perf_counter() - t0, 2)
    vram_stats = mesurer_vram_go()
    taille_disque_go = mesurer_taille_disque_go(out_path)

    metadata = {
        "model_in": str(model_in),
        "output_dir": str(out_path),
        "bits": bits,
        "group_size": group_size,
        "group_size_label": libelle_group_size(group_size),
        "desc_act": desc_act,
        "sym": sym,
        "n_calibration": len(calibration_dataset),
        "temps_quantif_sec": duree_sec,
        "pic_vram_quantif_go": vram_stats["vram_pic_go"],
        "taille_disque_go": taille_disque_go,
        "taille_theorique_go": estimer_taille_modele_go(group_size=group_size, bits=bits),
        "compatible_vllm": compat["compatible_vllm"],
        "compatible_marlin": compat["compatible_marlin"],
        "notes_compatibilite": compat["notes"],
    }

    (out_path / "iliacode_gptq_meta.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    del model
    liberer_memoire_gpu()
    return metadata


def selectionner_group_size_optimal(
    resultats: Sequence[Dict[str, Any]],
    max_ppl_degradation_pct: float = 2.0,
    max_vram_go: float = 6.5,
    require_vllm_compatible: bool = True,
    poids_memoire: float = 1.5,
) -> Dict[str, Any]:
    """Selectionne automatiquement le `group_size` optimal a partir des mesures experimentales.

    Criteres de decision (GenAI S3 + dimensionnement L4/Kaggle) :
    1. Respect de la compatibilite vLLM (et bonus pour le kernel rapide Marlin).
    2. Degradation de perplexite minimale par rapport a FP16 (`delta_ppl_pct <= max_ppl_degradation_pct`).
    3. Empreinte memoire contenue (`vram` ou `taille_disque_go <= max_vram_go`) pour liberer
       un maximum d'espace Cache KV.

    Fonction pure Python, entierement testable sans GPU via pytest.
    """
    if not resultats:
        raise ValueError("Aucun resultat fourni pour selectionner le group_size optimal.")

    def _taille_ref(item: Dict[str, Any]) -> float:
        for cle in ("vram_allouee_go", "taille_disque_go", "taille_theorique_go"):
            val = item.get(cle)
            if isinstance(val, (int, float)) and val > 0:
                return float(val)
        return estimer_taille_modele_go(int(item["group_size"]))

    candidats = list(resultats)
    if require_vllm_compatible:
        vllm_ok = [
            r
            for r in candidats
            if verifier_compatibilite_vllm(
                group_size=int(r["group_size"]),
                bits=int(r.get("bits", 4)),
                desc_act=bool(r.get("desc_act", False)),
                sym=bool(r.get("sym", True)),
            )["compatible_vllm"]
        ]
        if vllm_ok:
            candidats = vllm_ok

    eligibles = [
        r
        for r in candidats
        if float(r.get("delta_ppl_pct", 0.0)) <= max_ppl_degradation_pct
        and _taille_ref(r) <= max_vram_go
    ]

    pool = eligibles if eligibles else candidats
    taille_min = min(_taille_ref(r) for r in pool)

    def _score(item: Dict[str, Any]) -> Tuple[float, float, float]:
        gs = int(item["group_size"])
        compat = verifier_compatibilite_vllm(
            group_size=gs,
            bits=int(item.get("bits", 4)),
            desc_act=bool(item.get("desc_act", False)),
            sym=bool(item.get("sym", True)),
        )
        delta_pct = max(0.0, float(item.get("delta_ppl_pct", 0.0)))
        surcout_mem = _taille_ref(item) - taille_min
        penalite_non_marlin = 0.0 if compat["compatible_marlin"] else 0.75
        # Score composite a minimiser : privilegie fidelite (perplexite), memoire KV et Marlin
        score_composite = delta_pct + poids_memoire * surcout_mem + penalite_non_marlin
        return (score_composite, delta_pct, surcout_mem)

    meilleur = min(pool, key=_score)
    gs_opt = int(meilleur["group_size"])
    respecte_seuils = meilleur in eligibles

    justification = (
        f"group_size={libelle_group_size(gs_opt)} retenu : "
        f"delta_ppl={meilleur.get('delta_ppl_pct', 0.0):+.2f}%, "
        f"empreinte={_taille_ref(meilleur):.2f} Go, "
        f"compatible_marlin={verifier_compatibilite_vllm(gs_opt)['compatible_marlin']}. "
        + (
            "Respecte tous les seuils qualite et memoire."
            if respecte_seuils
            else "Meilleur compromis disponible (aucun candidat sous tous les seuils stricts)."
        )
    )

    return {
        "group_size_optimal": gs_opt,
        "group_size_label": libelle_group_size(gs_opt),
        "respecte_seuils": respecte_seuils,
        "justification": justification,
        "resultat_optimal": meilleur,
        "classement": sorted(pool, key=_score),
    }


def explorer_tailles_calibration(
    model_in: str,
    calibration_datasets: Dict[int, Sequence[Any]],
    eval_source: EvalSourceType,
    ref_fp16: Optional[Dict[str, Any]] = None,
    group_size: int = 128,
    work_tmp_dir: Optional[Union[str, Path]] = None,
    cleanup_models: bool = True,
    hf_token: Optional[str] = None,
    max_length_eval: int = 2048,
    stride_eval: int = 512,
) -> Dict[str, Any]:
    """Experience 1 : teste les tailles de calibration (128, 192, 256) a `group_size` fixe."""
    tmp_root = Path(work_tmp_dir) if work_tmp_dir else (TMP_DIR / "sweep_calibration")
    tmp_root.mkdir(parents=True, exist_ok=True)

    if ref_fp16 is None:
        ref_fp16 = evaluer_modele_fp16(
            model_in=model_in,
            eval_source=eval_source,
            max_length=max_length_eval,
            stride=stride_eval,
            hf_token=hf_token,
        )

    resultats: List[Dict[str, Any]] = []
    for n_calib in sorted(calibration_datasets.keys()):
        dataset = calibration_datasets[n_calib]
        run_dir = tmp_root / f"gptq_gs{group_size}_calib{n_calib}"
        meta_q = quantifier_modele_gptq(
            model_in=model_in,
            calibration_dataset=dataset,
            output_dir=run_dir,
            group_size=group_size,
            hf_token=hf_token,
        )
        eval_q = evaluer_modele_gptq(
            model_gptq_dir=run_dir,
            eval_source=eval_source,
            group_size=group_size,
            n_calibration=n_calib,
            max_length=max_length_eval,
            stride=stride_eval,
        )
        fusion = {**meta_q, **eval_q}
        resultats.append(fusion)

        if cleanup_models and run_dir.exists():
            shutil.rmtree(run_dir, ignore_errors=True)

    comparaison = comparer_resultats(ref_fp16, resultats)
    meilleur_calib = min(comparaison["resultats_gptq"], key=lambda r: float(r["perplexite"]))
    comparaison["n_calibration_optimal"] = int(meilleur_calib["n_calibration"])
    comparaison["meilleur_run"] = meilleur_calib
    return comparaison


def explorer_group_sizes(
    model_in: str,
    calibration_dataset: Sequence[Any],
    eval_source: EvalSourceType,
    ref_fp16: Optional[Dict[str, Any]] = None,
    group_sizes: Sequence[int] = GROUP_SIZES_DEFAUT,
    work_tmp_dir: Optional[Union[str, Path]] = None,
    cleanup_models: bool = True,
    hf_token: Optional[str] = None,
    max_length_eval: int = 2048,
    stride_eval: int = 512,
    max_ppl_degradation_pct: float = 2.0,
    max_vram_go: float = 6.5,
) -> Dict[str, Any]:
    """Experience 2 : teste les tailles de groupes de poids (-1, 256, 128, 64, 32)
    jusqu'a determiner le `group_size` optimal."""
    tmp_root = Path(work_tmp_dir) if work_tmp_dir else (TMP_DIR / "sweep_group_size")
    tmp_root.mkdir(parents=True, exist_ok=True)
    n_calib = len(calibration_dataset)

    if ref_fp16 is None:
        ref_fp16 = evaluer_modele_fp16(
            model_in=model_in,
            eval_source=eval_source,
            max_length=max_length_eval,
            stride=stride_eval,
            hf_token=hf_token,
        )

    resultats: List[Dict[str, Any]] = []
    for gs in group_sizes:
        tag = "row" if gs == -1 else str(gs)
        run_dir = tmp_root / f"gptq_gs{tag}_calib{n_calib}"
        meta_q = quantifier_modele_gptq(
            model_in=model_in,
            calibration_dataset=calibration_dataset,
            output_dir=run_dir,
            group_size=gs,
            hf_token=hf_token,
        )
        eval_q = evaluer_modele_gptq(
            model_gptq_dir=run_dir,
            eval_source=eval_source,
            group_size=gs,
            n_calibration=n_calib,
            max_length=max_length_eval,
            stride=stride_eval,
        )
        fusion = {**meta_q, **eval_q}
        resultats.append(fusion)

        if cleanup_models and run_dir.exists():
            shutil.rmtree(run_dir, ignore_errors=True)

    comparaison = comparer_resultats(ref_fp16, resultats)
    decision = selectionner_group_size_optimal(
        comparaison["resultats_gptq"],
        max_ppl_degradation_pct=max_ppl_degradation_pct,
        max_vram_go=max_vram_go,
    )
    comparaison["decision_optimale"] = decision
    return comparaison


def executer_pipeline_complet_gptq(
    source_calibration: Optional[SourceType] = None,
    eval_source: Optional[EvalSourceType] = None,
    model_in: str = MODEL_IN,
    final_output_dir: Optional[Union[str, Path]] = None,
    tailles_calibration: Iterable[int] = CALIBRATION_SIZES,
    group_sizes: Sequence[int] = GROUP_SIZES_DEFAUT,
    group_size_ref_calib: int = 128,
    max_seq_len: int = 1024,
    eval_ratio: float = 0.18,
    seed: int = 42,
    hf_token: Optional[str] = None,
    rapports_dir: Optional[Union[str, Path]] = None,
    preprocess_fn: Optional[PreprocessFn] = None,
) -> Dict[str, Any]:
    """Orchestre le pipeline experimental complet Brique 2 sur Kaggle :

    1. Charge les jeux de calibration definitifs figes (`brique2_serving/calibration_datasets_gptq/`,
       `128 ⊂ 192 ⊂ 256`, controles SHA-256) ou les construit depuis `source_calibration`.
       Par defaut, `eval_source` pointe vers le jeu de validation separe
       `brique2_serving/eval_datasets_gptq/validation_ppl.json` (0 chevauchement verifie).
       Si un depot brut est passe sans `eval_source` distinct, un split hold-out disjoint est applique en repli.
    2. Evalue le modele FP16 de reference (VRAM + Perplexite).
    3. Phase A : compare 128 vs 192 vs 256 extraits de calibration -> `n_calib_opt`.
    4. Phase B : compare `group_size` (-1 toute la ligne, 256, 128, 64, 32) -> `group_size_opt`.
    5. Phase C : genere et sauvegarde le modele final optimal dans `moteur_darija_gptq/`.
    6. Exporte les rapports JSON et Markdown comparatifs.
    """
    from transformers import AutoTokenizer

    token = hf_token or HF_TOKEN or None
    out_final = Path(final_output_dir) if final_output_dir else (WORK_DIR / "moteur_darija_gptq")
    rep_dir = Path(rapports_dir) if rapports_dir else WORK_DIR
    rep_dir.mkdir(parents=True, exist_ok=True)

    source_calib_eff: SourceType = source_calibration if source_calibration is not None else DEFAULT_CALIBRATION_DIR
    default_val_path = DEFAULT_EVAL_DATASETS_DIR / "validation_ppl.json"
    eval_source_arg = eval_source
    if eval_source_arg is None and default_val_path.is_file():
        eval_source_arg = default_val_path
        logger.info("Corpus de validation separe detecte et selectionne par defaut : %s", default_val_path)

    tokenizer = AutoTokenizer.from_pretrained(model_in, trust_remote_code=True, token=token)

    meme_source = False
    if eval_source_arg is None:
        meme_source = True
    elif isinstance(source_calib_eff, (str, Path)) and isinstance(eval_source_arg, (str, Path)):
        try:
            meme_source = Path(source_calib_eff).resolve() == Path(eval_source_arg).resolve()
        except Exception:
            meme_source = str(source_calib_eff) == str(eval_source_arg)

    eval_source_effectif: EvalSourceType
    if meme_source:
        logger.info(
            "Split hold-out strictement disjoint active (eval_ratio=%.2f) pour eviter toute fuite calib/eval.",
            eval_ratio,
        )
        jeux_calib, eval_source_effectif, _ = preparer_splits_calibration_et_eval(
            source=source_calib_eff,
            tailles=tailles_calibration,
            eval_ratio=eval_ratio,
            tokenizer=tokenizer,
            max_seq_len=max_seq_len,
            seed=seed,
            save_dir=rep_dir / "calibration_splits",
        )
    else:
        assert eval_source_arg is not None
        eval_source_effectif = eval_source_arg
        # Garde-fou anti-fuite a l'execution entre calibration et eval_source separe
        if isinstance(source_calib_eff, (str, Path)) and _est_dossier_splits_figes(source_calib_eff):
            verifier_integrite_splits_calibration(
                calib_dir=source_calib_eff,
                eval_datasets_dir=DEFAULT_EVAL_DATASETS_DIR if DEFAULT_EVAL_DATASETS_DIR.is_dir() else None,
                tailles=tailles_calibration,
            )
            textes_calib_ref = construire_jeux_calibration(
                source=source_calib_eff,
                tailles=(max(int(t) for t in tailles_calibration),),
                format_sortie="text",
                verifier_sha256=False,
            )[max(int(t) for t in tailles_calibration)]
            verifier_disjonction_calibration_eval(textes_calib_ref, eval_source_effectif)  # type: ignore[arg-type]

        jeux_calib = construire_jeux_calibration(
            source=source_calib_eff,
            tailles=tailles_calibration,
            tokenizer=tokenizer,
            max_seq_len=max_seq_len,
            seed=seed,
            save_dir=rep_dir / "calibration_splits",
            preprocess_fn=preprocess_fn,
        )

    ref_fp16 = evaluer_modele_fp16(
        model_in=model_in,
        eval_source=eval_source_effectif,
        hf_token=token,
    )

    # Phase A : influence de la taille de calibration (128 vs 192 vs 256)
    res_calib = explorer_tailles_calibration(
        model_in=model_in,
        calibration_datasets=jeux_calib,
        eval_source=eval_source_effectif,
        ref_fp16=ref_fp16,
        group_size=group_size_ref_calib,
        cleanup_models=True,
        hf_token=token,
    )
    n_calib_opt = res_calib["n_calibration_optimal"]

    # Phase B : recherche du group_size optimal (-1, 256, 128, 64, 32)
    res_gs = explorer_group_sizes(
        model_in=model_in,
        calibration_dataset=jeux_calib[n_calib_opt],
        eval_source=eval_source_effectif,
        ref_fp16=ref_fp16,
        group_sizes=group_sizes,
        cleanup_models=True,
        hf_token=token,
    )
    gs_opt = res_gs["decision_optimale"]["group_size_optimal"]

    # Phase C : sauvegarde definitive du modele optimal `moteur_darija_gptq/`
    meta_final = quantifier_modele_gptq(
        model_in=model_in,
        calibration_dataset=jeux_calib[n_calib_opt],
        output_dir=out_final,
        group_size=gs_opt,
        hf_token=token,
    )
    eval_final = evaluer_modele_gptq(
        model_gptq_dir=out_final,
        eval_source=eval_source_effectif,
        group_size=gs_opt,
        n_calibration=n_calib_opt,
    )

    tous_resultats = res_calib["resultats_gptq"] + res_gs["resultats_gptq"]
    synthese_globale = comparer_resultats(ref_fp16, tous_resultats)
    synthese_globale["environnement_gpu"] = detecter_environnement_gpu()
    synthese_globale["experience_calibration"] = {
        "n_calibration_optimal": n_calib_opt,
        "group_size_fixe": group_size_ref_calib,
        "resultats": res_calib["resultats_gptq"],
    }
    synthese_globale["experience_group_size"] = {
        "n_calibration_fixe": n_calib_opt,
        "decision_optimale": res_gs["decision_optimale"],
        "resultats": res_gs["resultats_gptq"],
    }
    synthese_globale["modele_final"] = {**meta_final, **eval_final}

    sauvegarder_rapport_json(synthese_globale, rep_dir / "rapport_perplexite_gptq.json")
    generer_rapport_markdown(synthese_globale, rep_dir / "rapport_perplexite_gptq.md")
    return synthese_globale


def _cli() -> None:
    default_calib = str(DEFAULT_CALIBRATION_DIR) if DEFAULT_CALIBRATION_DIR.is_dir() else None
    default_val_file = DEFAULT_EVAL_DATASETS_DIR / "validation_ppl.json"
    default_eval = str(default_val_file) if default_val_file.is_file() else None

    parser = argparse.ArgumentParser(
        description="Quantification GPTQ INT4 manuelle & comparaison perplexite (ILIACode Brique 2)"
    )
    parser.add_argument("--model-in", default=MODEL_IN, help="Modele FP16 source (HF ou dossier B1)")
    parser.add_argument(
        "--depot-dir",
        default=default_calib,
        required=(default_calib is None),
        help="Dossier splits figes calibration_datasets_gptq/ (defaut) ou chemin du depot B3",
    )
    parser.add_argument(
        "--eval-source",
        default=default_eval,
        help="Chemin corpus de validation separe (defaut: brique2_serving/eval_datasets_gptq/validation_ppl.json)",
    )
    parser.add_argument("--output-dir", default=str(WORK_DIR / "moteur_darija_gptq"), help="Dossier sortie modele")
    parser.add_argument(
        "--mode",
        choices=("single", "sweep-calib", "sweep-group", "full"),
        default="full",
        help="Mode d'execution : single (1 config), sweep-calib, sweep-group, ou full",
    )
    parser.add_argument("--calib-sizes", type=int, nargs="+", default=list(CALIBRATION_SIZES))
    parser.add_argument("--group-sizes", type=int, nargs="+", default=list(GROUP_SIZES_DEFAUT))
    parser.add_argument("--n-calib", type=int, default=128)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--eval-ratio", type=float, default=0.18, help="Part hold-out disjoint si --eval-source est omis")
    args = parser.parse_args()

    meme_source = args.eval_source is None or Path(args.eval_source).resolve() == Path(args.depot_dir).resolve()
    if args.mode == "single":
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.model_in, trust_remote_code=True, token=HF_TOKEN or None)
        calib = preparer_donnees_calibration(
            source=args.depot_dir,
            n_samples=args.n_calib,
            tokenizer=tok,
            max_seq_len=args.max_seq_len,
        )
        meta = quantifier_modele_gptq(
            model_in=args.model_in,
            calibration_dataset=calib,
            output_dir=args.output_dir,
            group_size=args.group_size,
        )
        print(json.dumps(meta, ensure_ascii=False, indent=2))
    elif args.mode == "sweep-calib":
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.model_in, trust_remote_code=True, token=HF_TOKEN or None)
        if meme_source:
            jeux, eval_eff, _ = preparer_splits_calibration_et_eval(
                args.depot_dir,
                tailles=args.calib_sizes,
                eval_ratio=args.eval_ratio,
                tokenizer=tok,
                max_seq_len=args.max_seq_len,
            )
        else:
            eval_eff = args.eval_source
            jeux = construire_jeux_calibration(
                args.depot_dir, tailles=args.calib_sizes, tokenizer=tok, max_seq_len=args.max_seq_len
            )
        res = explorer_tailles_calibration(args.model_in, jeux, eval_eff, group_size=args.group_size)
        print(generer_rapport_markdown(res))
    elif args.mode == "sweep-group":
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.model_in, trust_remote_code=True, token=HF_TOKEN or None)
        if meme_source:
            jeux, eval_eff, _ = preparer_splits_calibration_et_eval(
                args.depot_dir,
                tailles=(args.n_calib,),
                eval_ratio=args.eval_ratio,
                tokenizer=tok,
                max_seq_len=args.max_seq_len,
            )
            calib = jeux[args.n_calib]
        else:
            eval_eff = args.eval_source
            calib = preparer_donnees_calibration(
                args.depot_dir, n_samples=args.n_calib, tokenizer=tok, max_seq_len=args.max_seq_len
            )
        res = explorer_group_sizes(args.model_in, calib, eval_eff, group_sizes=args.group_sizes)
        print(generer_rapport_markdown(res))
    else:
        res = executer_pipeline_complet_gptq(
            source_calibration=args.depot_dir,
            eval_source=args.eval_source,
            model_in=args.model_in,
            final_output_dir=args.output_dir,
            tailles_calibration=args.calib_sizes,
            group_sizes=args.group_sizes,
            eval_ratio=args.eval_ratio,
        )
        print(generer_rapport_markdown(res))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    _cli()
