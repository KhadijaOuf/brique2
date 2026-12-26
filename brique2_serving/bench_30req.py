"""Brique 2 (Etudiant 2.3) — Benchmark 1 puis 30 requetes simultanees (FP16 vs GPTQ INT4).

Envoie d'abord 1 requete seule (`B = 1`), puis 30 requetes en parallele (`B = 30`) via
`asyncio` + `httpx.AsyncClient` afin de mesurer :
- Latence totale par requete (s) et latence moyenne par token (ms/token),
- Debit individuel (tokens/s/utilisateur) et debit agrege du serveur (tokens/s),
- Taux de succes HTTP et verification de la protection `Bearer $CLE_ILIACODE`.

Les prompts peuvent etre passes en parametre (ex: extraits du futur depot B3).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import httpx

import shared.config as shared_config
from brique2_serving.client_vllm import DEFAULT_MODEL_NAME, formulaire


async def _envoyer_une_requete(
    client: httpx.AsyncClient,
    endpoint: str,
    headers: Dict[str, str],
    prompt: str,
    type_demande: str,
    model: str,
    max_tokens: int,
) -> Dict[str, Any]:
    payload = formulaire(
        messages=[{"role": "user", "content": prompt}],
        type_demande=type_demande,
        model=model,
        max_tokens=max_tokens,
        stream=False,
    )
    t0 = time.perf_counter()
    try:
        resp = await client.post(endpoint, json=payload, headers=headers)
        duree = time.perf_counter() - t0
        if resp.status_code != 200:
            return {
                "ok": False,
                "status_code": resp.status_code,
                "duree_sec": round(duree, 4),
                "completion_tokens": 0,
                "prompt_tokens": 0,
                "erreur": resp.text[:300],
            }

        data = resp.json()
        usage = data.get("usage") or {}
        comp_tokens = int(usage.get("completion_tokens") or 0)
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        if comp_tokens == 0:
            # Estimation de repli si le serveur ne renvoie pas `usage`
            texte = ((data.get("choices") or [{}])[0].get("message") or {}).get("content", "")
            comp_tokens = max(1, len(texte.split()))

        ms_par_token = (duree * 1000.0) / comp_tokens
        tok_par_sec = comp_tokens / duree if duree > 0 else 0.0
        return {
            "ok": True,
            "status_code": 200,
            "duree_sec": round(duree, 4),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": comp_tokens,
            "ms_par_token": round(ms_par_token, 2),
            "tokens_par_sec": round(tok_par_sec, 2),
        }
    except Exception as exc:
        return {
            "ok": False,
            "status_code": 0,
            "duree_sec": round(time.perf_counter() - t0, 4),
            "completion_tokens": 0,
            "prompt_tokens": 0,
            "erreur": str(exc),
        }


def _agreger_lot(resultats: Sequence[Dict[str, Any]], duree_murale_sec: float) -> Dict[str, Any]:
    reussis = [r for r in resultats if r.get("ok")]
    total_tokens = sum(int(r.get("completion_tokens", 0)) for r in reussis)
    latences = [float(r["duree_sec"]) for r in reussis]
    ms_tokens = [float(r["ms_par_token"]) for r in reussis if "ms_par_token" in r]
    debits_user = [float(r["tokens_par_sec"]) for r in reussis if "tokens_par_sec" in r]

    debit_total = round(total_tokens / duree_murale_sec, 2) if duree_murale_sec > 0 else 0.0
    p95_latence = (
        round(sorted(latences)[min(len(latences) - 1, max(0, math.ceil(0.95 * len(latences)) - 1))], 3) if latences else None
    )

    return {
        "nb_requetes": len(resultats),
        "nb_succes": len(reussis),
        "nb_echecs": len(resultats) - len(reussis),
        "duree_murale_sec": round(duree_murale_sec, 3),
        "total_tokens_generes": total_tokens,
        "debit_total_tokens_s": debit_total,
        "debit_moyen_par_user_tokens_s": round(statistics.mean(debits_user), 2) if debits_user else 0.0,
        "latence_moyenne_ms_par_token": round(statistics.mean(ms_tokens), 2) if ms_tokens else None,
        "latence_mediane_req_sec": round(statistics.median(latences), 3) if latences else None,
        "latence_p95_req_sec": p95_latence,
    }


async def executer_benchmark_async(
    prompts: Sequence[str],
    *,
    nb_paralleles: int = 30,
    type_demande: str = "explication",
    model: Optional[str] = None,
    max_tokens: int = 200,
    url_vllm: Optional[str] = None,
    api_key: Optional[str] = None,
    timeout: float = 120.0,
    etiquette: str = "GPTQ_INT4",
) -> Dict[str, Any]:
    """Execute le benchmark officiel Brique 2 : 1 requete seule puis `nb_paralleles` en parallele."""
    if not prompts:
        raise ValueError("Fournissez au moins un prompt dans `prompts` pour lancer le benchmark.")

    base_url = (url_vllm if url_vllm is not None else getattr(shared_config, "URL_COLAB_VLLM", "http://127.0.0.1:8000/v1")).rstrip("/")
    endpoint = f"{base_url}/chat/completions" if base_url.endswith("/v1") else f"{base_url}/v1/chat/completions"
    cle = api_key if api_key is not None else (getattr(shared_config, "CLE_ILIACODE", "") or os.getenv("CLE_ILIACODE", ""))
    headers = {"Content-Type": "application/json"}
    if cle:
        headers["Authorization"] = f"Bearer {cle}"
    modele_cible = model or DEFAULT_MODEL_NAME

    limits = httpx.Limits(max_connections=max(64, nb_paralleles + 10), max_keepalive_connections=nb_paralleles)
    async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:
        # Phase 1 : 1 requete seule (B = 1)
        t0_single = time.perf_counter()
        res_single = await _envoyer_une_requete(
            client=client,
            endpoint=endpoint,
            headers=headers,
            prompt=prompts[0],
            type_demande=type_demande,
            model=modele_cible,
            max_tokens=max_tokens,
        )
        b1_stats = _agreger_lot([res_single], time.perf_counter() - t0_single)

        # Phase 2 : N requetes simultanees (B = 30 par defaut)
        prompts_lot = [prompts[i % len(prompts)] for i in range(nb_paralleles)]
        t0_batch = time.perf_counter()
        taches = [
            _envoyer_une_requete(
                client=client,
                endpoint=endpoint,
                headers=headers,
                prompt=p,
                type_demande=type_demande,
                model=modele_cible,
                max_tokens=max_tokens,
            )
            for p in prompts_lot
        ]
        res_batch = await asyncio.gather(*taches)
        bn_stats = _agreger_lot(res_batch, time.perf_counter() - t0_batch)

    return {
        "etiquette": etiquette,
        "endpoint": endpoint,
        "modele": modele_cible,
        "max_tokens": max_tokens,
        "single_request_B1": b1_stats,
        "concurrent_batch": bn_stats,
    }


def lancer_benchmark(
    prompts: Sequence[str],
    **kwargs: Any,
) -> Dict[str, Any]:
    """Wrapper synchrone pratique pour appeler le benchmark depuis un script ou notebook Kaggle."""
    return asyncio.run(executer_benchmark_async(prompts=prompts, **kwargs))


def comparer_benchmarks(
    bench_fp16: Dict[str, Any],
    bench_gptq: Dict[str, Any],
    output_md_path: Optional[Union[str, Path]] = None,
) -> str:
    """Genere un tableau Markdown comparant FP16 vs GPTQ INT4 sur B=1 et B=30."""
    f1 = bench_fp16["single_request_B1"]
    g1 = bench_gptq["single_request_B1"]
    f30 = bench_fp16["concurrent_batch"]
    g30 = bench_gptq["concurrent_batch"]

    gain_b1 = (
        f"{g1['debit_total_tokens_s'] / f1['debit_total_tokens_s']:.2f}x"
        if f1["debit_total_tokens_s"] > 0
        else "—"
    )
    gain_b30 = (
        f"{g30['debit_total_tokens_s'] / f30['debit_total_tokens_s']:.2f}x"
        if f30["debit_total_tokens_s"] > 0
        else "—"
    )

    lignes = [
        "# Benchmark vLLM — 1 puis 30 Requetes Simultanees (FP16 vs GPTQ INT4)",
        "",
        "| Scenario | Metrique | FP16 | GPTQ INT4 | Gain |",
        "| :--- | :--- | :---: | :---: | :---: |",
        f"| **B = 1** | Latence (ms/token) | {f1['latence_moyenne_ms_par_token']} | {g1['latence_moyenne_ms_par_token']} | — |",
        f"| **B = 1** | Debit (tokens/s) | {f1['debit_total_tokens_s']} | {g1['debit_total_tokens_s']} | **{gain_b1}** |",
        f"| **B = {g30['nb_requetes']}** | Duree murale (s) | {f30['duree_murale_sec']} | {g30['duree_murale_sec']} | — |",
        f"| **B = {g30['nb_requetes']}** | Latence moyenne (ms/token) | {f30['latence_moyenne_ms_par_token']} | {g30['latence_moyenne_ms_par_token']} | — |",
        f"| **B = {g30['nb_requetes']}** | Debit/user (tokens/s) | {f30['debit_moyen_par_user_tokens_s']} | {g30['debit_moyen_par_user_tokens_s']} | — |",
        f"| **B = {g30['nb_requetes']}** | **Debit total (tokens/s)** | {f30['debit_total_tokens_s']} | **{g30['debit_total_tokens_s']}** | **{gain_b30}** |",
        f"| **B = {g30['nb_requetes']}** | Requetes reussies | {f30['nb_succes']}/{f30['nb_requetes']} | {g30['nb_succes']}/{g30['nb_requetes']} | — |",
    ]
    md = "\n".join(lignes) + "\n"
    if output_md_path is not None:
        chemin = Path(output_md_path)
        chemin.parent.mkdir(parents=True, exist_ok=True)
        chemin.write_text(md, encoding="utf-8")
    return md


def _charger_prompts_fichier(chemin: Union[str, Path]) -> List[str]:
    path = Path(chemin)
    contenu = path.read_text(encoding="utf-8").strip()
    if path.suffix.lower() == ".json":
        data = json.loads(contenu)
        if isinstance(data, list):
            return [x if isinstance(x, str) else x.get("prompt", x.get("question", "")) for x in data]
    return [ligne.strip() for ligne in contenu.splitlines() if ligne.strip()]


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Benchmark vLLM 1 puis 30 requetes (ILIACode Brique 2)")
    parser.add_argument("--prompts-file", required=True, help="Fichier (.txt ou .json) contenant les prompts de test")
    parser.add_argument("--nb-paralleles", type=int, default=30)
    parser.add_argument("--max-tokens", type=int, default=200)
    parser.add_argument("--etiquette", default="GPTQ_INT4")
    parser.add_argument("--model", default=None)
    parser.add_argument("--url", default=None)
    parser.add_argument("--api-key", default=None, help="Cle Bearer vLLM (defaut: CLE_ILIACODE)")
    parser.add_argument("--output-json", default=None)
    args = parser.parse_args()

    prompts = _charger_prompts_fichier(args.prompts_file)
    res = lancer_benchmark(
        prompts=prompts,
        nb_paralleles=args.nb_paralleles,
        max_tokens=args.max_tokens,
        etiquette=args.etiquette,
        model=args.model,
        url_vllm=args.url,
        api_key=args.api_key,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    if args.output_json:
        Path(args.output_json).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    _cli()
