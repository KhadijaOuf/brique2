"""Runner & generateur de bilans Markdown pour le protocole ILIACode `smart27`.

Garantit :
- Configuration commune identique (`config_commune_smart27.json`) entre les 2 lots :
  * Lot `exp1_exp2` (19 configs, piste `sym=True` / Marlin)
  * Lot `exp3_exp4` (8 configs, piste `sym=False` / asymetrique)
- Patch automatique et idempotent de compatibilite `GPTQModel 7.15+` & `float16` sur
  GPU pre-Ampere (Tesla T4, compute capability < 8.0).
- Sauvegarde atomique JSON + generation/mise a jour automatique du rapport Markdown
  (`bilan_exp1_exp2.md`, `bilan_exp3_exp4.md`) apres chaque configuration.
- Selection interne pre-enregistree par experience (E1, E2, E3, E4) et fonction de
  fusion/comparaison finale des 2 lots.
"""

from __future__ import annotations

import inspect
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from brique2_serving.quantize_gptq import verifier_compatibilite_vllm
from brique2_serving.smoke_test_gptq import (
    identifiant_config,
    sauvegarder_json_atomique,
)

DEFAULT_SMART27_CONFIG = Path(__file__).with_name("config_commune_smart27.json")


def charger_config_commune(path: Union[str, Path] = DEFAULT_SMART27_CONFIG) -> Dict[str, Any]:
    """Charge la configuration commune `smart27`."""
    chemin = Path(path)
    return json.loads(chemin.read_text(encoding="utf-8"))


def installer_patch_compat_gptqmodel_t4() -> Dict[str, Any]:
    """Applique de maniere idempotente les 4 correctifs GPTQModel 7.15+ / Tesla T4.

    1. Retire `token=` transmis par erreur a `Qwen2ForCausalLM.__init__` -> utilise `HF_TOKEN`.
    2. Convertit `device_map="auto"` -> `device="cuda:0"` si `device_map` n'est plus supporte.
    3. Enveloppe `model.quantize(..., batch_size=...)` dans `CalibrationConfig(...)`.
    4. Force `torch.float16` sur GPU pre-Ampere (ex. Tesla T4, cc 7.5 < 8.0) pour eviter
       `RuntimeError: gemm input type at::BFloat16 and output type float`.
    """
    info: Dict[str, Any] = {
        "gptqmodel_disponible": False,
        "calibration_config_actif": False,
        "force_fp16_pre_ampere": False,
        "patch_deja_actif": False,
    }
    try:
        import torch
        import gptqmodel  # type: ignore
        from gptqmodel import GPTQModel  # type: ignore
    except ImportError:
        return info

    info["gptqmodel_disponible"] = True
    is_pre_ampere = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] < 8
    info["force_fp16_pre_ampere"] = bool(is_pre_ampere)

    calib_cfg_cls = getattr(gptqmodel, "CalibrationConfig", None)
    info["calibration_config_actif"] = calib_cfg_cls is not None

    if getattr(GPTQModel.load, "_iliacode_smart27_patched", False):
        info["patch_deja_actif"] = True
        return info

    real_load = getattr(GPTQModel.load, "_iliacode_orig", GPTQModel.load)
    sig_load = set(inspect.signature(real_load).parameters.keys())

    def _patched_load(*args: Any, **kwargs: Any) -> Any:
        tok = kwargs.pop("token", None)
        if tok and not os.environ.get("HF_TOKEN"):
            os.environ["HF_TOKEN"] = str(tok)
        if "device_map" in kwargs and "device_map" not in sig_load:
            dm = kwargs.pop("device_map")
            if "device" in sig_load and "device" not in kwargs and dm == "auto":
                kwargs["device"] = "cuda:0"
        model = real_load(*args, **kwargs)
        if is_pre_ampere:
            for mod in (model, getattr(model, "model", None)):
                if mod is not None and hasattr(mod, "to"):
                    try:
                        mod.to(torch.float16)
                    except Exception:
                        pass
        if (
            calib_cfg_cls is not None
            and hasattr(model, "quantize")
            and not getattr(model.quantize, "_iliacode_q_patched", False)
        ):
            orig_q = model.quantize

            def _patched_q(calibration: Any, *q_args: Any, **q_kwargs: Any) -> Any:
                if "batch_size" in q_kwargs:
                    bs = q_kwargs.pop("batch_size")
                    if not isinstance(calibration, calib_cfg_cls):
                        calibration = calib_cfg_cls(dataset=calibration, batch_size=bs)
                return orig_q(calibration, *q_args, **q_kwargs)

            _patched_q._iliacode_q_patched = True  # type: ignore[attr-defined]
            model.quantize = _patched_q
        return model

    _patched_load._iliacode_orig = real_load  # type: ignore[attr-defined]
    _patched_load._iliacode_smart27_patched = True  # type: ignore[attr-defined]
    GPTQModel.load = staticmethod(_patched_load)
    return info


def construire_configs_smart27(
    lot: str = "all",
    config_commune: Optional[Mapping[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Construit la liste exacte et ordonnee des configs pour un lot (`exp1_exp2`, `exp3_exp4`, `all`)."""
    cfg = dict(config_commune) if config_commune is not None else charger_config_commune()
    lot_norm = lot.strip().lower()
    if lot_norm not in ("exp1_exp2", "exp3_exp4", "all"):
        raise ValueError(f"Lot inconnu '{lot}'. Attendu : 'exp1_exp2', 'exp3_exp4', ou 'all'.")

    tailles = [int(x) for x in cfg["tailles_calibration"]]
    gs_main = [int(x) for x in cfg["group_sizes_grille_principale"]]
    gs_abl = [int(x) for x in cfg["group_sizes_ablation"]]
    n_abl = int(cfg["n_calib_ablation"])
    bits = int(cfg.get("bits", 4))

    configs: List[Dict[str, Any]] = []
    for exp in cfg["experiences"]:
        if lot_norm != "all" and exp["lot"] != lot_norm:
            continue
        da = bool(exp["desc_act"])
        sym = bool(exp["sym"])
        if exp["type_grille"] == "complete_3x5":
            for n_calib in sorted(tailles):
                for gs in gs_main:
                    cid = identifiant_config(da, sym, n_calib, gs, bits=bits)
                    configs.append(
                        {
                            "config_id": cid,
                            "exp_id": exp["exp_id"],
                            "lot": exp["lot"],
                            "role": f"{exp['exp_id']}_grille_principale",
                            "desc_act": da,
                            "sym": sym,
                            "n_calibration": n_calib,
                            "group_size": gs,
                            "bits": bits,
                            "compatibilite": verifier_compatibilite_vllm(
                                group_size=gs, bits=bits, desc_act=da, sym=sym
                            ),
                        }
                    )
        else:
            for gs in gs_abl:
                cid = identifiant_config(da, sym, n_abl, gs, bits=bits)
                configs.append(
                    {
                        "config_id": cid,
                        "exp_id": exp["exp_id"],
                        "lot": exp["lot"],
                        "role": f"{exp['exp_id']}_ablation_c{n_abl}",
                        "desc_act": da,
                        "sym": sym,
                        "n_calibration": n_abl,
                        "group_size": gs,
                        "bits": bits,
                        "compatibilite": verifier_compatibilite_vllm(
                            group_size=gs, bits=bits, desc_act=da, sym=sym
                        ),
                    }
                )
    return configs


def _score_candidat(item: Mapping[str, Any], regle: Mapping[str, Any]) -> Tuple[float, float, int, int]:
    delta_pct = float(item["delta_ppl_pct"])
    taille_go = float(item.get("taille_disque_go") or item.get("taille_theorique_go") or 6.0)
    ref_go = float(regle.get("reference_taille_go", 5.0))
    poids = float(regle.get("poids_memoire_go", 1.5))
    score = delta_pct + poids * max(0.0, taille_go - ref_go)
    gs = int(item["group_size"])
    gs_key = -999999 if gs == -1 else -gs  # per-channel (-1) prefere pour memoire a score egal
    return (round(score, 6), round(taille_go, 4), gs_key, int(item["n_calibration"]))


def selectionner_gagnant_par_experience(
    resultats_configs: Sequence[Mapping[str, Any]],
    config_commune: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Selectionne le meilleur candidat interne pour chaque experience (E1, E2, E3, E4) selon la regle pre-enregistree."""
    cfg = dict(config_commune) if config_commune is not None else charger_config_commune()
    regle = cfg["regle_selection_interne"]
    req_vllm = bool(regle.get("require_vllm_compatible", True))
    max_deg = float(regle.get("max_ppl_degradation_pct", 2.0))
    max_vram = float(regle.get("max_vram_go", 6.5))

    groupes: Dict[str, List[Mapping[str, Any]]] = {}
    for r in resultats_configs:
        exp_id = str(r.get("exp_id") or "")
        if not exp_id:
            da, sym = bool(r.get("desc_act")), bool(r.get("sym"))
            exp_id = {
                (False, True): "E1",
                (True, True): "E2",
                (False, False): "E3",
                (True, False): "E4",
            }.get((da, sym), "UNKNOWN")
        groupes.setdefault(exp_id, []).append(r)

    gagnants: Dict[str, Dict[str, Any]] = {}
    for exp_id in sorted(groupes.keys()):
        items = groupes[exp_id]
        termines = [
            x for x in items
            if x.get("statut") == "termine" and isinstance(x.get("delta_ppl_pct"), (int, float))
        ]
        admissibles = []
        for x in termines:
            if req_vllm and not x.get("compatible_vllm", True):
                continue
            if float(x["delta_ppl_pct"]) > max_deg:
                continue
            t_go = x.get("taille_disque_go") or x.get("taille_theorique_go")
            if t_go is not None and float(t_go) > max_vram:
                continue
            admissibles.append(x)

        if admissibles:
            meilleur = min(admissibles, key=lambda x: _score_candidat(x, regle))
            sc = _score_candidat(meilleur, regle)[0]
            gagnants[exp_id] = {
                "exp_id": exp_id,
                "config_id": meilleur["config_id"],
                "statut_selection": "admissible",
                "score_compromis": sc,
                "desc_act": meilleur["desc_act"],
                "sym": meilleur["sym"],
                "n_calibration": meilleur["n_calibration"],
                "group_size": meilleur["group_size"],
                "perplexite": meilleur.get("perplexite"),
                "delta_ppl_pct": meilleur.get("delta_ppl_pct"),
                "taille_disque_go": meilleur.get("taille_disque_go"),
                "compatible_marlin": meilleur.get("compatible_marlin"),
                "nb_admissibles": len(admissibles),
                "nb_termines": len(termines),
                "nb_total": len(items),
            }
        elif termines:
            # Aucun ne respecte tous les seuils : on signale le moins mauvais sans le declarer admissible
            meilleur = min(termines, key=lambda x: float(x["delta_ppl_pct"]))
            gagnants[exp_id] = {
                "exp_id": exp_id,
                "config_id": meilleur["config_id"],
                "statut_selection": "hors_seuil_meilleur_repli",
                "score_compromis": _score_candidat(meilleur, regle)[0],
                "desc_act": meilleur["desc_act"],
                "sym": meilleur["sym"],
                "n_calibration": meilleur["n_calibration"],
                "group_size": meilleur["group_size"],
                "perplexite": meilleur.get("perplexite"),
                "delta_ppl_pct": meilleur.get("delta_ppl_pct"),
                "taille_disque_go": meilleur.get("taille_disque_go"),
                "compatible_marlin": meilleur.get("compatible_marlin"),
                "nb_admissibles": 0,
                "nb_termines": len(termines),
                "nb_total": len(items),
            }
        else:
            gagnants[exp_id] = {
                "exp_id": exp_id,
                "config_id": None,
                "statut_selection": "aucun_run_termine",
                "nb_admissibles": 0,
                "nb_termines": 0,
                "nb_total": len(items),
            }
    return gagnants


def generer_bilan_smart27_markdown(
    etat: Mapping[str, Any],
    output_md_path: Union[str, Path],
    titre: str = "Bilan Expériences GPTQ `smart27`",
    config_commune: Optional[Mapping[str, Any]] = None,
) -> str:
    """Genere un rapport Markdown complet, lisible et pret pour investigation/LaTeX."""
    cfg = dict(config_commune) if config_commune is not None else charger_config_commune()
    fp16 = etat.get("reference_fp16") or {}
    configs = list(etat.get("configurations") or [])
    gpu = etat.get("environnement_gpu") or {}
    regle = cfg["regle_selection_interne"]

    # Enrichir exp_id si absent
    for c in configs:
        if not c.get("exp_id"):
            c["exp_id"] = {
                (False, True): "E1",
                (True, True): "E2",
                (False, False): "E3",
                (True, False): "E4",
            }.get((bool(c.get("desc_act")), bool(c.get("sym"))), "?")

    nb_term = sum(1 for c in configs if c.get("statut") == "termine")
    nb_ech = sum(1 for c in configs if c.get("statut") == "echec")
    gagnants = selectionner_gagnant_par_experience(configs, config_commune=cfg)

    lignes = [
        f"# {titre}",
        "",
        f"- **Run ID** : `{etat.get('run_id', 'N/A')}`",
        f"- **Protocole** : `{cfg['protocol_version']}` | **Date mise à jour (UTC)** : `{datetime.now(timezone.utc).isoformat()}`",
        f"- **Modèle source** : `{etat.get('model_in', cfg['model_in'])}` | **Graine** : `{etat.get('seed', cfg['seed'])}`",
        f"- **GPU détecté** : `{gpu.get('nb_gpus', '?')}x` — VRAM totale `{gpu.get('vram_totale_go', '?')} Go`",
        f"- **Avancement** : **`{nb_term}` terminées** | **`{nb_ech}` échecs** | `{len(configs)}` enregistrées",
        f"- **Règle de sélection pré-enregistrée** : vLLM obligatoire=`{regle['require_vllm_compatible']}`, Δ PPL ≤ `{regle['max_ppl_degradation_pct']}%`, VRAM ≤ `{regle['max_vram_go']} Go`, score = `{regle['formule_score']}`",
        "",
        "## 1. Référence Baseline FP16 (Validation)",
        "",
    ]

    if fp16:
        lignes.append(
            f"- **PPL globale FP16** : **`{fp16.get('perplexite', '—')}`** | Tokens évalués : `{fp16.get('nb_tokens_evalues', '—')}` | "
            f"Temps éval : `{fp16.get('temps_eval_sec', '—')} s` | Pic VRAM : `{fp16.get('vram_pic_go', '—')} Go`"
        )
        par_cat = fp16.get("par_categorie") or {}
        if par_cat:
            lignes.extend(
                [
                    "",
                    "| Catégorie | PPL FP16 | Tokens évalués |",
                    "| :--- | :---: | :---: |",
                ]
            )
            for cat, m in sorted(par_cat.items()):
                lignes.append(f"| `{cat}` | **{m.get('perplexite', '—')}** | {m.get('nb_tokens_evalues', '—')} |")
    else:
        lignes.append("- *Baseline FP16 non renseignée.*")

    lignes.extend(
        [
            "",
            "## 2. Gagnants internes retenus par expérience",
            "",
            "| Exp | Config ID gagnante | Statut sélection | `desc_act` | `sym` | Calib | `group_size` | PPL Val | Δ PPL (%) | Disque (Go) | Score | Marlin |",
            "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for exp_id, g in gagnants.items():
        if g.get("config_id"):
            dpct = f"{g['delta_ppl_pct']:+.2f}%" if isinstance(g.get("delta_ppl_pct"), (int, float)) else "—"
            lignes.append(
                f"| **{exp_id}** | `{g['config_id']}` | `{g['statut_selection']}` | `{g['desc_act']}` | `{g['sym']}` | "
                f"{g['n_calibration']} | `{g['group_size']}` | **{g.get('perplexite', '—')}** | {dpct} | "
                f"{g.get('taille_disque_go', '—')} | `{g.get('score_compromis', '—')}` | `{g.get('compatible_marlin')}` |"
            )
        else:
            lignes.append(f"| **{exp_id}** | — | `{g['statut_selection']}` | — | — | — | — | — | — | — | — | — |")

    lignes.extend(
        [
            "",
            "## 3. Tableau complet des configurations évaluées",
            "",
            "| Exp | Config ID | `desc_act` | `sym` | Calib | `group_size` | Statut | Total (min) | Disque (Go) | PPL Val | Δ PPL (%) | Marlin | Gen OK |",
            "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for r in configs:
        tt = round(float(r.get("temps_total_sec") or 0.0) / 60.0, 2)
        dpct = f"{r['delta_ppl_pct']:+.2f}%" if isinstance(r.get("delta_ppl_pct"), (int, float)) else "—"
        gen_ok = (r.get("sanity_generation") or {}).get("ok")
        gen_txt = "OUI" if gen_ok is True else ("NON" if gen_ok is False else "—")
        lignes.append(
            f"| {r.get('exp_id', '?')} | `{r.get('config_id')}` | `{r.get('desc_act')}` | `{r.get('sym')}` | "
            f"{r.get('n_calibration')} | `{r.get('group_size')}` | `{r.get('statut')}` | {tt} | "
            f"{r.get('taille_disque_go', '—')} | {r.get('perplexite', '—')} | {dpct} | "
            f"`{r.get('compatible_marlin')}` | {gen_txt} |"
        )

    # Section 4 : Detail PPL par categorie pour les runs termines
    termines = [r for r in configs if r.get("statut") == "termine" and r.get("par_categorie")]
    if termines:
        cats = sorted({k for r in termines for k in (r.get("par_categorie") or {}).keys()})
        lignes.extend(
            [
                "",
                "## 4. Détail PPL (Δ %) par catégorie",
                "",
                "| Exp | Config ID | " + " | ".join(f"`{c}`" for c in cats) + " |",
                "| :---: | :--- | " + " | ".join(":---:" for _ in cats) + " |",
            ]
        )
        for r in termines:
            pc = r.get("par_categorie") or {}
            cellules = []
            for c in cats:
                m = pc.get(c)
                if m:
                    d = m.get("delta_ppl_pct")
                    d_txt = f" ({d:+.1f}%)" if isinstance(d, (int, float)) else ""
                    cellules.append(f"{m.get('perplexite', '—')}{d_txt}")
                else:
                    cellules.append("—")
            lignes.append(f"| {r.get('exp_id', '?')} | `{r.get('config_id')}` | " + " | ".join(cellules) + " |")

    # Section 5 : Erreurs eventuelles
    echecs = [r for r in configs if r.get("statut") == "echec"]
    if echecs:
        lignes.extend(["", "## 5. Journal des erreurs rencontrées", ""])
        for r in echecs:
            lignes.append(f"- **`{r.get('config_id')}`** ({r.get('exp_id', '?')}) : `{r.get('erreur', 'inconnue')}`")

    contenu = "\n".join(lignes) + "\n"
    cible = Path(output_md_path)
    cible.parent.mkdir(parents=True, exist_ok=True)
    tmp_md = cible.with_name(cible.name + ".tmp")
    tmp_md.write_text(contenu, encoding="utf-8")
    os.replace(str(tmp_md), str(cible))
    return contenu


def fusionner_et_comparer_lots(
    json_exp1_exp2: Union[str, Path],
    json_exp3_exp4: Union[str, Path],
    output_json: Union[str, Path] = "resultats_smart27_fusionnes.json",
    output_md: Union[str, Path] = "comparaison_finale_smart27.md",
    config_commune: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Fusionne les 2 fichiers JSON produits sur Kaggle (Membre A + Membre B) et genere le bilan comparatif."""
    cfg = dict(config_commune) if config_commune is not None else charger_config_commune()
    e12 = json.loads(Path(json_exp1_exp2).read_text(encoding="utf-8"))
    e34 = json.loads(Path(json_exp3_exp4).read_text(encoding="utf-8"))

    # Garde-fous d'equite scientifique
    alertes: List[str] = []
    if e12.get("model_in") != e34.get("model_in"):
        alertes.append(f"model_in different : {e12.get('model_in')} vs {e34.get('model_in')}")
    if e12.get("seed") != e34.get("seed"):
        alertes.append(f"seed differente : {e12.get('seed')} vs {e34.get('seed')}")

    ppl_a = (e12.get("reference_fp16") or {}).get("perplexite")
    ppl_b = (e34.get("reference_fp16") or {}).get("perplexite")
    if ppl_a is not None and ppl_b is not None and abs(float(ppl_a) - float(ppl_b)) > 0.05:
        alertes.append(f"Baseline FP16 divergente : {ppl_a} vs {ppl_b} (verifier les splits !)")

    fusion_configs = list(e12.get("configurations") or []) + list(e34.get("configurations") or [])
    gagnants = selectionner_gagnant_par_experience(fusion_configs, config_commune=cfg)

    etat_fusion = {
        "run_id": f"fusion_{cfg['protocol_version']}",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_in": e12.get("model_in"),
        "seed": e12.get("seed"),
        "environnement_gpu": e12.get("environnement_gpu") or e34.get("environnement_gpu") or {},
        "reference_fp16": e12.get("reference_fp16") or e34.get("reference_fp16") or {},
        "alertes_integrite": alertes,
        "gagnants_par_experience": gagnants,
        "configurations": fusion_configs,
    }
    sauvegarder_json_atomique(etat_fusion, output_json)
    md = generer_bilan_smart27_markdown(
        etat_fusion,
        output_md_path=output_md,
        titre="Comparaison Finale Fusionnée — 4 Expériences GPTQ (`smart27`)",
        config_commune=cfg,
    )
    if alertes:
        alerte_txt = "\n> **Alertes d'intégrité détectées lors de la fusion :**\n" + "\n".join(f"> - {a}" for a in alertes) + "\n"
        Path(output_md).write_text(md + alerte_txt, encoding="utf-8")
    return etat_fusion
