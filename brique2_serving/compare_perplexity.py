"""Brique 2 (Etudiant 2.1) — Comparaison de perplexite & VRAM avant (FP16) vs apres (GPTQ INT4).

Toutes les fonctions sont parametrees sur le corpus d'evaluation (`eval_source`), qui sera
fourni ulterieurement a partir du depot Brique 3 (`depot_entreprise/`) ou d'un jeu fige
(code + FR + EN + Darija).

Methode de calcul :
- Perplexite par fenetre glissante avec recouvrement (strided sliding window, standard
  Hugging Face / GPTQ) en masquant les tokens de contexte par `-100` dans `labels`.
- Accumulation de la negative log-likelihood en `float64` pour la stabilite numerique.
- Compatible Kaggle GPU (T4 x2 / P100) avec liberation memoire stricte entre modeles.
"""

from __future__ import annotations

import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from brique2_serving.calibration_data import collecter_extraits_depot

EvalSourceType = Union[str, Path, Sequence[str], Mapping[str, Sequence[str]]]


def liberer_memoire_gpu() -> None:
    """Force le ramasse-miettes Python et vide le cache CUDA (indispensable sur Kaggle)."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except ImportError:
        pass


def mesurer_vram_go() -> Dict[str, float]:
    """Mesure la VRAM CUDA allouee et le pic sur l'ensemble des GPUs visibles (en Go base 10)."""
    try:
        import torch

        if not torch.cuda.is_available():
            return {"vram_allouee_go": 0.0, "vram_pic_go": 0.0, "nb_gpus": 0}
        nb_gpus = torch.cuda.device_count()
        allouee = sum(torch.cuda.memory_allocated(i) for i in range(nb_gpus))
        pic = sum(torch.cuda.max_memory_allocated(i) for i in range(nb_gpus))
        return {
            "vram_allouee_go": round(allouee / 1e9, 3),
            "vram_pic_go": round(pic / 1e9, 3),
            "nb_gpus": nb_gpus,
        }
    except ImportError:
        return {"vram_allouee_go": 0.0, "vram_pic_go": 0.0, "nb_gpus": 0}


def reinitialiser_pic_vram() -> None:
    """Reinitialise les compteurs de pic VRAM sur tous les GPUs CUDA."""
    try:
        import torch

        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                torch.cuda.reset_peak_memory_stats(i)
    except ImportError:
        pass


def mesurer_taille_disque_go(model_dir: Union[str, Path]) -> float:
    """Calcule la taille totale sur disque (Go base 10) des poids d'un dossier modele."""
    racine = Path(model_dir)
    if not racine.exists():
        return 0.0
    if racine.is_file():
        return round(racine.stat().st_size / 1e9, 3)

    poids_exts = {".safetensors", ".bin", ".pt", ".pth"}
    total_octets = 0
    for fichier in racine.rglob("*"):
        if fichier.is_file() and fichier.suffix.lower() in poids_exts:
            total_octets += fichier.stat().st_size
    if total_octets == 0:
        total_octets = sum(f.stat().st_size for f in racine.rglob("*") if f.is_file())
    return round(total_octets / 1e9, 3)


def charger_corpus_evaluation(
    eval_source: EvalSourceType,
    masquer_secrets_actif: bool = True,
) -> Dict[str, List[str]]:
    """Charge un corpus d'evaluation fige sous forme `{categorie: [textes...]}`.

    Formats acceptes :
    - `dict[str, list[str]]` : ex. `{"code": [...], "fr": [...], "darija": [...]}`
    - `list[str]` : regroupe sous `{"global": [...]}`
    - `Path | str` vers un fichier `.json` / `.jsonl` / `.txt`
    - `Path | str` vers un dossier (ex: `depot_entreprise/` de B3), reparti automatiquement
      par categorie (`code`, `docs`, `tickets`).
    """
    if isinstance(eval_source, Mapping):
        corpus = {
            str(cat): [t for t in textes if isinstance(t, str) and t.strip()]
            for cat, textes in eval_source.items()
        }
        corpus = {k: v for k, v in corpus.items() if v}
        if not corpus:
            raise ValueError("Le dictionnaire de corpus d'evaluation est vide.")
        return corpus

    if isinstance(eval_source, (str, Path)):
        chemin = Path(eval_source)
        if not chemin.exists():
            raise FileNotFoundError(
                f"Source d'evaluation '{chemin}' introuvable. "
                "Passez un fichier JSON/JSONL fige, le dossier B3, ou un dict/list de textes."
            )
        if chemin.is_file() and chemin.suffix.lower() == ".json":
            data = json.loads(chemin.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return charger_corpus_evaluation(data, masquer_secrets_actif=masquer_secrets_actif)
            if isinstance(data, list):
                return charger_corpus_evaluation(
                    [x if isinstance(x, str) else x.get("texte", x.get("text", "")) for x in data],
                    masquer_secrets_actif=masquer_secrets_actif,
                )

        extraits = collecter_extraits_depot(
            depot_dir=chemin,
            masquer_secrets_actif=masquer_secrets_actif,
            decoupage_semantique=True,
            filtrer_injections_prompt=True,
            normaliser_darija_arabizi=True,
        )
        par_cat: Dict[str, List[str]] = {}
        for item in extraits:
            par_cat.setdefault(item["categorie"], []).append(item["texte"])
        if not par_cat:
            raise ValueError(f"Aucun texte exploitable trouve dans '{chemin}'.")
        return par_cat

    # Sequence de chaines
    textes = [t for t in eval_source if isinstance(t, str) and t.strip()]
    if not textes:
        raise ValueError("La sequence de textes d'evaluation est vide.")
    return {"global": textes}


def _obtenir_device_entree(model: Any, device: Optional[str] = None) -> Any:
    """Determine le device d'entree d'un modele (compatible single-GPU et device_map='auto')."""
    import torch

    if device is not None:
        return torch.device(device)
    if hasattr(model, "hf_device_map") and isinstance(model.hf_device_map, dict):
        for cle, dev in model.hf_device_map.items():
            if "embed" in cle and dev not in ("cpu", "disk"):
                return torch.device(f"cuda:{dev}" if isinstance(dev, int) else dev)
        for dev in model.hf_device_map.values():
            if dev not in ("cpu", "disk"):
                return torch.device(f"cuda:{dev}" if isinstance(dev, int) else dev)
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def calculer_perplexite_sur_textes(
    model: Any,
    tokenizer: Any,
    textes: Sequence[str],
    max_length: int = 2048,
    stride: int = 512,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """Calcule la perplexite exacte par fenetre glissante (strided sliding window).

    Formule :
        PPL = exp( (1 / T) * sum_{t=1..T} -log P(x_t | x_{<t}) )

    Les tokens de contexte chevauches sont masques avec `-100` pour ne jamais etre
    comptabilises deux fois dans la perte moyenne.
    """
    import torch

    if not textes:
        raise ValueError("La liste `textes` pour le calcul de perplexite est vide.")
    if stride <= 0 or stride > max_length:
        raise ValueError(f"stride ({stride}) doit verifier 0 < stride <= max_length ({max_length}).")

    model.eval()
    target_device = _obtenir_device_entree(model, device=device)

    sep = tokenizer.eos_token or "\n\n"
    texte_concatene = sep.join(t.strip() for t in textes if t and t.strip())
    enc = tokenizer(texte_concatene, return_tensors="pt", add_special_tokens=False)
    input_ids = enc["input_ids"]
    seq_len = int(input_ids.size(1))
    if seq_len < 2:
        raise ValueError("Corpus d'evaluation trop court (< 2 tokens).")

    nll_totale = 0.0
    nb_tokens_evalues = 0
    prev_end_loc = 0
    t0 = time.perf_counter()

    with torch.no_grad():
        for begin_loc in range(0, seq_len, stride):
            end_loc = min(begin_loc + max_length, seq_len)
            trg_len = end_loc - prev_end_loc
            if trg_len <= 0:
                break

            chunk_ids = input_ids[:, begin_loc:end_loc].to(target_device)
            target_ids = chunk_ids.clone()
            # Masque les tokens deja evalues dans la fenetre precedente
            target_ids[:, :-trg_len] = -100

            # Nombre reel de predictions effectuees par la loss decalee (shift logits/labels)
            # La loss Hugging Face decale labels[:, 1:] vs logits[:, :-1]
            labels_decales = target_ids[:, 1:]
            nb_tokens_fenetre = int((labels_decales != -100).sum().item())
            if nb_tokens_fenetre == 0:
                prev_end_loc = end_loc
                if end_loc == seq_len:
                    break
                continue

            outputs = model(input_ids=chunk_ids, labels=target_ids)
            loss_val = float(outputs.loss.detach().float().item())
            if math.isfinite(loss_val):
                nll_totale += loss_val * nb_tokens_fenetre
                nb_tokens_evalues += nb_tokens_fenetre

            prev_end_loc = end_loc
            if end_loc == seq_len:
                break

    duree = round(time.perf_counter() - t0, 2)
    if nb_tokens_evalues == 0:
        raise RuntimeError("Aucun token valide n'a pu etre evalue (loss non finie).")

    nll_moyenne = nll_totale / nb_tokens_evalues
    perplexite = math.exp(min(nll_moyenne, 50.0))

    return {
        "perplexite": round(perplexite, 4),
        "nll_moyenne": round(nll_moyenne, 6),
        "nb_tokens_evalues": nb_tokens_evalues,
        "nb_textes": len(textes),
        "temps_eval_sec": duree,
    }


def evaluer_modele_sur_corpus(
    model: Any,
    tokenizer: Any,
    eval_corpus: Mapping[str, Sequence[str]],
    max_length: int = 2048,
    stride: int = 512,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """Evalue la perplexite globale et par categorie (code / docs / darija...) sur un modele charge."""
    par_categorie: Dict[str, Dict[str, Any]] = {}
    tous_textes: List[str] = []

    for cat, textes in eval_corpus.items():
        if not textes:
            continue
        tous_textes.extend(textes)
        if len(eval_corpus) > 1:
            par_categorie[cat] = calculer_perplexite_sur_textes(
                model=model,
                tokenizer=tokenizer,
                textes=textes,
                max_length=max_length,
                stride=stride,
                device=device,
            )

    global_res = calculer_perplexite_sur_textes(
        model=model,
        tokenizer=tokenizer,
        textes=tous_textes,
        max_length=max_length,
        stride=stride,
        device=device,
    )
    return {
        "global": global_res,
        "par_categorie": par_categorie,
    }


def evaluer_modele_fp16(
    model_in: str,
    eval_source: EvalSourceType,
    max_length: int = 2048,
    stride: int = 512,
    hf_token: Optional[str] = None,
    device_map: str = "auto",
) -> Dict[str, Any]:
    """Charge le modele de reference FP16 (ex: moteur_darija/ ou Qwen2.5-Coder-7B-Instruct),
    mesure sa VRAM et sa perplexite, puis libere completement la memoire GPU."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    corpus = charger_corpus_evaluation(eval_source)
    liberer_memoire_gpu()
    reinitialiser_pic_vram()

    tokenizer = AutoTokenizer.from_pretrained(
        model_in,
        trust_remote_code=True,
        token=hf_token or None,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_in,
        dtype=torch.float16,
        device_map=device_map,
        trust_remote_code=True,
        token=hf_token or None,
    )

    vram_charge = mesurer_vram_go()
    eval_res = evaluer_modele_sur_corpus(
        model=model,
        tokenizer=tokenizer,
        eval_corpus=corpus,
        max_length=max_length,
        stride=stride,
    )
    vram_final = mesurer_vram_go()

    taille_disque = mesurer_taille_disque_go(model_in) if Path(model_in).exists() else None

    resultat = {
        "nom": "FP16 (Reference)",
        "modele": str(model_in),
        "format": "FP16",
        "bits": 16,
        "group_size": None,
        "n_calibration": None,
        "perplexite": eval_res["global"]["perplexite"],
        "nll_moyenne": eval_res["global"]["nll_moyenne"],
        "nb_tokens_evalues": eval_res["global"]["nb_tokens_evalues"],
        "temps_eval_sec": eval_res["global"]["temps_eval_sec"],
        "par_categorie": eval_res["par_categorie"],
        "vram_allouee_go": vram_charge["vram_allouee_go"],
        "vram_pic_go": vram_final["vram_pic_go"],
        "taille_disque_go": taille_disque,
    }

    del model
    liberer_memoire_gpu()
    return resultat


def evaluer_modele_gptq(
    model_gptq_dir: Union[str, Path],
    eval_source: EvalSourceType,
    group_size: Optional[int] = None,
    n_calibration: Optional[int] = None,
    max_length: int = 2048,
    stride: int = 512,
    device_map: str = "auto",
) -> Dict[str, Any]:
    """Charge un modele quantifie GPTQ INT4, mesure VRAM/disque/perplexite, puis libere le GPU."""
    from transformers import AutoTokenizer

    corpus = charger_corpus_evaluation(eval_source)
    model_path = str(model_gptq_dir)
    liberer_memoire_gpu()
    reinitialiser_pic_vram()

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    # Utilise GPTQModel en priorite, avec repli AutoModelForCausalLM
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
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=torch.float16,
            device_map=device_map,
            trust_remote_code=True,
        )

    vram_charge = mesurer_vram_go()
    eval_res = evaluer_modele_sur_corpus(
        model=model,
        tokenizer=tokenizer,
        eval_corpus=corpus,
        max_length=max_length,
        stride=stride,
    )
    vram_final = mesurer_vram_go()
    taille_disque = mesurer_taille_disque_go(model_path)

    gs_label = "toute la ligne (-1)" if group_size == -1 else str(group_size)
    resultat = {
        "nom": f"GPTQ INT4 (gs={gs_label}, calib={n_calibration})",
        "modele": model_path,
        "format": "GPTQ_INT4",
        "bits": 4,
        "group_size": group_size,
        "group_size_label": gs_label,
        "n_calibration": n_calibration,
        "perplexite": eval_res["global"]["perplexite"],
        "nll_moyenne": eval_res["global"]["nll_moyenne"],
        "nb_tokens_evalues": eval_res["global"]["nb_tokens_evalues"],
        "temps_eval_sec": eval_res["global"]["temps_eval_sec"],
        "par_categorie": eval_res["par_categorie"],
        "vram_allouee_go": vram_charge["vram_allouee_go"],
        "vram_pic_go": vram_final["vram_pic_go"],
        "taille_disque_go": taille_disque,
    }

    del model
    liberer_memoire_gpu()
    return resultat


def _verdict_perplexite(delta_pct: float) -> str:
    if delta_pct <= 1.0:
        return "EXCELLENT"
    if delta_pct <= 2.0:
        return "BON"
    if delta_pct <= 5.0:
        return "ACCEPTABLE"
    return "DEGRADE"


def comparer_resultats(
    ref_fp16: Dict[str, Any],
    resultats_gptq: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compare systematiquement chaque modele GPTQ INT4 a la reference FP16.

    Fonction pure Python (sans GPU), directement testable par pytest.
    """
    ppl_fp16 = float(ref_fp16["perplexite"])
    vram_fp16 = float(ref_fp16.get("vram_allouee_go") or 0.0)
    if ppl_fp16 <= 0:
        raise ValueError(f"Perplexite FP16 invalide : {ppl_fp16}")

    comparaisons: List[Dict[str, Any]] = []
    for res in resultats_gptq:
        ppl_q = float(res["perplexite"])
        vram_q = float(res.get("vram_allouee_go") or 0.0)
        delta_ppl = round(ppl_q - ppl_fp16, 4)
        delta_pct = round(((ppl_q - ppl_fp16) / ppl_fp16) * 100.0, 2)
        gain_vram = round(vram_fp16 - vram_q, 3) if vram_fp16 > 0 and vram_q > 0 else None
        ratio_vram = round(vram_fp16 / vram_q, 2) if vram_fp16 > 0 and vram_q > 0 else None

        entree = dict(res)
        entree.update(
            {
                "ppl_fp16_ref": ppl_fp16,
                "delta_ppl": delta_ppl,
                "delta_ppl_pct": delta_pct,
                "gain_vram_go": gain_vram,
                "ratio_compression_vram": ratio_vram,
                "verdict": _verdict_perplexite(delta_pct),
            }
        )
        comparaisons.append(entree)

    return {
        "reference_fp16": ref_fp16,
        "resultats_gptq": comparaisons,
    }


def generer_rapport_markdown(
    comparaison: Dict[str, Any],
    output_md_path: Optional[Union[str, Path]] = None,
) -> str:
    """Genere un tableau Markdown pret pour la soutenance comparant FP16 vs GPTQ INT4."""
    ref = comparaison["reference_fp16"]
    lignes = [
        "# Comparaison Perplexite & Empreinte Memoire — FP16 vs GPTQ INT4",
        "",
        f"- **Modele de reference (FP16)** : `{ref.get('modele', 'N/A')}`",
        f"- **Tokens evalues** : `{ref.get('nb_tokens_evalues', 'N/A')}`",
        "",
        "| Modele / Configuration | Calibration | Group Size | VRAM (Go) | Disque (Go) | Perplexite (PPL) | Delta PPL | Delta (%) | Verdict |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        (
            f"| **FP16 (Reference)** | — | — | {ref.get('vram_allouee_go', '—')} | "
            f"{ref.get('taille_disque_go') or '—'} | **{ref['perplexite']:.4f}** | 0.0000 | 0.00% | REF |"
        ),
    ]

    for item in comparaison.get("resultats_gptq", []):
        gs = item.get("group_size")
        gs_txt = "toute la ligne (-1)" if gs == -1 else str(gs)
        calib_txt = str(item.get("n_calibration") or "—")
        disque = item.get("taille_disque_go")
        disque_txt = f"{disque:.2f}" if isinstance(disque, (int, float)) else "—"
        vram = item.get("vram_allouee_go")
        vram_txt = f"{vram:.2f}" if isinstance(vram, (int, float)) else "—"
        lignes.append(
            f"| {item.get('nom', 'GPTQ INT4')} | {calib_txt} | {gs_txt} | {vram_txt} | "
            f"{disque_txt} | {item['perplexite']:.4f} | {item['delta_ppl']:+.4f} | "
            f"{item['delta_ppl_pct']:+.2f}% | **{item['verdict']}** |"
        )

    contenu = "\n".join(lignes) + "\n"
    if output_md_path is not None:
        chemin = Path(output_md_path)
        chemin.parent.mkdir(parents=True, exist_ok=True)
        chemin.write_text(contenu, encoding="utf-8")
    return contenu


def sauvegarder_rapport_json(
    comparaison: Dict[str, Any],
    output_json_path: Union[str, Path],
) -> Path:
    """Sauvegarde le rapport complet de comparaison au format JSON."""
    chemin = Path(output_json_path)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    chemin.write_text(json.dumps(comparaison, ensure_ascii=False, indent=2), encoding="utf-8")
    return chemin
