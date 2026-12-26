"""Brique 2 — Evaluateur automatique pass@1 / pass@k avec execution isolee, IC de Wilson et test de McNemar.

Concu pour la Phase 4 (evaluation finale des modeles FP16 vs gagnants GPTQ INT4) :
- Charge un fichier `.jsonl` de taches Python executables (avec tests unitaires integres).
- Extrait proprement le code Python depuis une reponse brute de LLM (blocs Markdown ou code brut).
- Execute chaque solution dans un sous-processus Python isole avec timeout strict (defaut 5 s).
- Calcule `pass@1` (ou estimateur sans biais `pass@k`), l'erreur-type `sqrt(p(1-p)/n)`,
  l'intervalle de confiance de Wilson a 95%, et la ventilation par langue et par difficulte.
- Fournit `comparer_pass_at_1_mcnemar()` pour comparer deux modeles apparies sur les memes `n` taches.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def charger_taches_pass_at_1(path: Union[str, Path]) -> List[Dict[str, Any]]:
    """Charge les taches executables depuis un fichier JSONL."""
    chemin = Path(path)
    if not chemin.exists():
        raise FileNotFoundError(f"Fichier de taches pass@1 introuvable : '{chemin}'")
    taches: List[Dict[str, Any]] = []
    for num, ligne in enumerate(chemin.read_text(encoding="utf-8").splitlines(), start=1):
        s = ligne.strip()
        if not s:
            continue
        obj = json.loads(s)
        for cle in ("task_id", "prompt", "tests", "entry_point"):
            if cle not in obj:
                raise ValueError(f"Ligne {num} : cle obligatoire '{cle}' manquante dans {chemin.name}")
        taches.append(obj)
    if not taches:
        raise ValueError(f"Aucune tache trouvee dans '{chemin}'")
    return taches


def extraire_code_python(reponse_brute: str, entry_point: Optional[str] = None) -> str:
    """Extrait le bloc de code Python pertinent d'une reponse LLM (avec ou sans balises Markdown)."""
    if not reponse_brute:
        return ""
    blocs = CODE_FENCE_RE.findall(reponse_brute)
    if blocs:
        if entry_point:
            for b in blocs:
                if f"def {entry_point}" in b:
                    return b.strip()
        return max(blocs, key=len).strip()

    # Repli sans balise ``` : demarre a la premiere ligne d'import/def si du texte precede
    lignes = reponse_brute.strip().splitlines()
    for idx, l in enumerate(lignes):
        ls = l.lstrip()
        if ls.startswith(("from ", "import ", "def ", "class ", "@")):
            return "\n".join(lignes[idx:]).strip()
    return reponse_brute.strip()


def executer_tache_isolee(
    code_solution: str,
    tests_code: str,
    timeout_sec: float = 5.0,
) -> Dict[str, Any]:
    """Execute `code_solution` suivi de `tests_code` dans un sous-processus isole avec timeout."""
    script = f"{code_solution}\n\n# --- TESTS UNITAIRES ---\n{tests_code}\n"
    t0 = time.perf_counter()

    with tempfile.NamedTemporaryFile("w", suffix=".py", encoding="utf-8", delete=False) as tf:
        tf.write(script)
        script_path = Path(tf.name)

    try:
        proc = subprocess.run(
            [sys.executable, "-I", str(script_path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
        )
        duree_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        ok = proc.returncode == 0
        stderr_txt = (proc.stderr or "").strip()
        stdout_txt = (proc.stdout or "").strip()
        erreur = None if ok else (stderr_txt or stdout_txt or f"returncode={proc.returncode}")
        return {
            "passed": ok,
            "timeout": False,
            "duree_ms": duree_ms,
            "erreur": erreur[-500:] if erreur else None,
        }
    except subprocess.TimeoutExpired:
        return {
            "passed": False,
            "timeout": True,
            "duree_ms": round(timeout_sec * 1000.0, 2),
            "erreur": f"Timeout depasse ({timeout_sec}s)",
        }
    finally:
        try:
            script_path.unlink(missing_ok=True)
        except OSError:
            pass


def calculer_stats_proportion(nb_succes: int, total: int, z: float = 1.959964) -> Dict[str, Any]:
    """Calcule taux `p`, erreur-type `sqrt(p(1-p)/n)` et intervalle de confiance de Wilson a 95%."""
    if total <= 0:
        raise ValueError("total doit etre strictement positif.")
    if not (0 <= nb_succes <= total):
        raise ValueError(f"nb_succes ({nb_succes}) invalide pour total={total}.")

    p = nb_succes / total
    se = math.sqrt((p * (1.0 - p)) / total)

    denom = 1.0 + (z * z) / total
    centre = (p + (z * z) / (2.0 * total)) / denom
    marge = (z / denom) * math.sqrt((p * (1.0 - p) / total) + (z * z) / (4.0 * total * total))
    wilson_lo = max(0.0, centre - marge)
    wilson_hi = min(1.0, centre + marge)

    return {
        "n": total,
        "reussies": nb_succes,
        "taux": round(p, 4),
        "taux_pct": round(p * 100.0, 2),
        "erreur_type": round(se, 4),
        "erreur_type_pct": round(se * 100.0, 2),
        "sigma": round(se, 4),
        "sigma_pct": round(se * 100.0, 2),
        "ic_wilson_95": [round(wilson_lo, 4), round(wilson_hi, 4)],
        "ic_wilson_95_pct": [round(wilson_lo * 100.0, 2), round(wilson_hi * 100.0, 2)],
    }


def comparer_bruit_cours(
    p_a: float,
    n_a: int,
    p_b: float,
    n_b: int,
    seuil_sigma: float = 2.0,
) -> Dict[str, Any]:
    """Compare deux proportions selon la regle du cours GenAI (S1 slide 22 & S3 slide 16).

    - Bruit individuel : ``sigma = sqrt(p * (1 - p) / n)``
    - Bruit de l'ecart : ``sigma_ecart = sqrt(sigma_a^2 + sigma_b^2)``
    - Decision : ``|p_b - p_a| >= 2 * sigma_ecart`` departage au-dela du bruit.
    """
    if n_a <= 0 or n_b <= 0:
        raise ValueError("n_a et n_b doivent etre strictement positifs.")
    if not (0.0 <= p_a <= 1.0 and 0.0 <= p_b <= 1.0):
        raise ValueError("p_a et p_b doivent appartenir a [0, 1].")

    sigma_a = math.sqrt((p_a * (1.0 - p_a)) / n_a)
    sigma_b = math.sqrt((p_b * (1.0 - p_b)) / n_b)
    sigma_ecart = math.sqrt((sigma_a * sigma_a) + (sigma_b * sigma_b))
    delta = p_b - p_a
    if sigma_ecart > 0.0:
        ratio_sigma = abs(delta) / sigma_ecart
    else:
        ratio_sigma = float("inf") if abs(delta) > 0.0 else 0.0

    au_dela_du_bruit = ratio_sigma >= seuil_sigma
    if not au_dela_du_bruit:
        verdict = "dans_le_bruit"
    elif delta > 0.0:
        verdict = "gain_significatif"
    else:
        verdict = "baisse_significative"

    return {
        "p_a_pct": round(p_a * 100.0, 2),
        "p_b_pct": round(p_b * 100.0, 2),
        "n_a": n_a,
        "n_b": n_b,
        "sigma_a_pct": round(sigma_a * 100.0, 2),
        "sigma_b_pct": round(sigma_b * 100.0, 2),
        "sigma_ecart_pct": round(sigma_ecart * 100.0, 2),
        "seuil_2sigma_pct": round(seuil_sigma * sigma_ecart * 100.0, 2),
        "delta_b_moins_a_pct": round(delta * 100.0, 2),
        "ratio_sigma": round(ratio_sigma, 2) if math.isfinite(ratio_sigma) else None,
        "au_dela_du_bruit": au_dela_du_bruit,
        "verdict_cours": verdict,
    }


def estimateur_pass_at_k(n: int, c: int, k: int) -> float:
    """Estimateur sans biais de Chen et al. (Codex / HumanEval) : 1 - C(n-c, k) / C(n, k)."""
    if k <= 0 or k > n:
        raise ValueError(f"k ({k}) doit verifier 1 <= k <= n ({n}).")
    if n - c < k:
        return 1.0
    return 1.0 - (math.comb(n - c, k) / math.comb(n, k))


def comparer_pass_at_1_mcnemar(
    eval_a: Mapping[str, Any],
    eval_b: Mapping[str, Any],
) -> Dict[str, Any]:
    """Compare deux evaluations pass@1 sur les memes taches via le test binomial exact de McNemar."""
    map_a = {d["task_id"]: bool(d["passed"]) for d in eval_a["details"]}
    map_b = {d["task_id"]: bool(d["passed"]) for d in eval_b["details"]}
    communs = sorted(set(map_a) & set(map_b))
    if not communs:
        raise ValueError("Aucune tache commune entre les deux evaluations.")

    a_seul = sum(1 for tid in communs if map_a[tid] and not map_b[tid])
    b_seul = sum(1 for tid in communs if not map_a[tid] and map_b[tid])
    tous_deux_ok = sum(1 for tid in communs if map_a[tid] and map_b[tid])
    tous_deux_ko = sum(1 for tid in communs if not map_a[tid] and not map_b[tid])

    n_disc = a_seul + b_seul
    if n_disc == 0:
        p_val = 1.0
    else:
        k = min(a_seul, b_seul)
        p_val = min(1.0, 2.0 * sum(math.comb(n_disc, i) for i in range(k + 1)) / (2 ** n_disc))

    delta_pct = round(
        (eval_b["global"]["taux"] - eval_a["global"]["taux"]) * 100.0,
        2,
    )
    return {
        "nb_taches_communes": len(communs),
        "tous_deux_ok": tous_deux_ok,
        "tous_deux_ko": tous_deux_ko,
        "a_seul_ok": a_seul,
        "b_seul_ok": b_seul,
        "delta_b_moins_a_pct": delta_pct,
        "mcnemar_p_value": round(p_val, 6),
        "significatif_5pct": p_val < 0.05,
    }


def evaluer_solutions_pass_at_1(
    taches: Sequence[Mapping[str, Any]],
    generateur_fn: Callable[[Mapping[str, Any]], str],
    timeout_sec: float = 5.0,
) -> Dict[str, Any]:
    """Evalue un modele (via `generateur_fn(tache) -> texte_reponse`) sur toutes les taches pass@1."""
    t0 = time.perf_counter()
    details: List[Dict[str, Any]] = []
    par_langue: Dict[str, List[bool]] = defaultdict(list)
    par_diff: Dict[str, List[bool]] = defaultdict(list)

    for tache in taches:
        reponse = generateur_fn(tache)
        code = extraire_code_python(reponse, entry_point=tache.get("entry_point"))
        exec_res = executer_tache_isolee(code, str(tache["tests"]), timeout_sec=timeout_sec)

        passed = bool(exec_res["passed"])
        lang = str(tache.get("langue_prompt", "inconnu"))
        diff = str(tache.get("difficulte", "inconnu"))
        par_langue[lang].append(passed)
        par_diff[diff].append(passed)

        details.append(
            {
                "task_id": tache["task_id"],
                "langue_prompt": lang,
                "difficulte": diff,
                "domaine": tache.get("domaine", "inconnu"),
                "passed": passed,
                "timeout": exec_res["timeout"],
                "duree_ms": exec_res["duree_ms"],
                "erreur": exec_res["erreur"],
            }
        )

    nb_ok = sum(1 for d in details if d["passed"])
    return {
        "global": calculer_stats_proportion(nb_ok, len(details)),
        "par_langue": {
            lang: calculer_stats_proportion(sum(lst), len(lst))
            for lang, lst in sorted(par_langue.items())
        },
        "par_difficulte": {
            diff: calculer_stats_proportion(sum(lst), len(lst))
            for diff, lst in sorted(par_diff.items())
        },
        "temps_total_sec": round(time.perf_counter() - t0, 2),
        "details": details,
    }


def creer_generateur_hf_local(
    model: Any,
    tokenizer: Any,
    max_new_tokens: int = 384,
    temperature: float = 0.0,
) -> Callable[[Mapping[str, Any]], str]:
    """Construit un `generateur_fn` deterministe (temperature=0.0 par defaut) pour un modele HF/GPTQ charge."""
    import torch
    from brique2_serving.compare_perplexity import _obtenir_device_entree

    target_device = _obtenir_device_entree(model)
    model.eval()

    def _generer(tache: Mapping[str, Any]) -> str:
        messages = [
            {
                "role": "system",
                "content": (
                    "Tu es un developpeur Python senior. Reponds uniquement par un bloc de code Python "
                    "autonome et executable respectant exactement la signature demandee, sans explication."
                ),
            },
            {
                "role": "user",
                "content": f"{tache['prompt']}\n\nSignature exacte :\n```python\n{tache['signature']}\n```",
            },
        ]
        if hasattr(tokenizer, "apply_chat_template"):
            texte_entree = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            texte_entree = f"{messages[0]['content']}\n\n{messages[1]['content']}\n\n```python\n"

        enc = tokenizer(texte_entree, return_tensors="pt").to(target_device)
        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": tokenizer.eos_token_id,
        }
        if temperature <= 0.0:
            gen_kwargs["do_sample"] = False
        else:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = 0.95

        with torch.no_grad():
            out = model.generate(**enc, **gen_kwargs)
        nouveaux = out[0][enc["input_ids"].shape[1] :]
        return tokenizer.decode(nouveaux, skip_special_tokens=True)

    return _generer
