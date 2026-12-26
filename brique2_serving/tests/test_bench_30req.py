"""Tests unitaires pytest pour `brique2_serving/bench_30req.py`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

import brique2_serving.bench_30req as bench_mod
from brique2_serving.bench_30req import (
    _charger_prompts_fichier,
    comparer_benchmarks,
    lancer_benchmark,
)

ROOT_DIR = Path(__file__).resolve().parent.parent.parent


def _patch_async_client(monkeypatch: pytest.MonkeyPatch, handler: Any) -> None:
    """Remplace httpx.AsyncClient dans bench_30req par un client branche sur MockTransport."""
    real_async_client = httpx.AsyncClient

    def _factory(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        kwargs.pop("limits", None)
        return real_async_client(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(bench_mod.httpx, "AsyncClient", _factory)


def test_lancer_benchmark_b1_et_b30_avec_auth_et_fallback_usage(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifie B=1 puis B=N en parallele, en-tete Bearer, usage explicite et repli sans usage."""
    appels = {"count": 0, "auth_headers": []}

    def handler(request: httpx.Request) -> httpx.Response:
        appels["count"] += 1
        appels["auth_headers"].append(request.headers.get("Authorization"))
        if request.headers.get("Authorization") != "Bearer cle-bench-ok":
            return httpx.Response(401, json={"error": "Unauthorized"})
        # Une requete sans champ `usage` pour tester l'estimation de repli
        if appels["count"] == 2:
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "un deux trois quatre cinq"}}]},
            )
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "Reponse benchmark valide."}}],
                "usage": {"prompt_tokens": 18, "completion_tokens": 20},
            },
        )

    _patch_async_client(monkeypatch, handler)

    res = lancer_benchmark(
        prompts=["Explique la fonction clamp.", "Ecris un test pytest."],
        nb_paralleles=6,
        max_tokens=128,
        url_vllm="http://mock-vllm.local/v1",
        api_key="cle-bench-ok",
        etiquette="GPTQ_INT4_TEST",
    )

    assert res["etiquette"] == "GPTQ_INT4_TEST"
    assert res["endpoint"] == "http://mock-vllm.local/v1/chat/completions"
    assert appels["count"] == 1 + 6
    assert all(h == "Bearer cle-bench-ok" for h in appels["auth_headers"])

    b1 = res["single_request_B1"]
    assert b1["nb_requetes"] == 1 and b1["nb_succes"] == 1 and b1["nb_echecs"] == 0
    assert b1["total_tokens_generes"] == 20
    assert b1["debit_total_tokens_s"] > 0

    bn = res["concurrent_batch"]
    assert bn["nb_requetes"] == 6 and bn["nb_succes"] == 6 and bn["nb_echecs"] == 0
    # 5 requetes x 20 tokens + 1 requete fallback (5 mots) = 105 tokens
    assert bn["total_tokens_generes"] == 105
    assert bn["latence_mediane_req_sec"] is not None
    assert bn["latence_p95_req_sec"] is not None


def test_lancer_benchmark_erreurs_http_et_prompts_vides(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifie le rejet d'une liste de prompts vide et la comptabilisation propre des HTTP 401/500."""
    with pytest.raises(ValueError, match="au moins un prompt"):
        lancer_benchmark(prompts=[])

    def handler_401(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text="Unauthorized")

    _patch_async_client(monkeypatch, handler_401)
    res = lancer_benchmark(
        prompts=["Test 401"],
        nb_paralleles=3,
        url_vllm="http://mock-vllm.local",
        api_key="",
    )
    assert res["endpoint"] == "http://mock-vllm.local/v1/chat/completions"
    assert res["single_request_B1"]["nb_echecs"] == 1
    assert res["concurrent_batch"]["nb_echecs"] == 3
    assert res["concurrent_batch"]["nb_succes"] == 0
    assert res["concurrent_batch"]["latence_p95_req_sec"] is None


def test_comparer_benchmarks_et_export_markdown(tmp_path: Path) -> None:
    """Verifie le calcul des gains B=1 / B=30, la gestion d'un debit nul et l'export Markdown."""
    bench_fp16 = {
        "single_request_B1": {
            "latence_moyenne_ms_par_token": 25.0,
            "debit_total_tokens_s": 40.0,
        },
        "concurrent_batch": {
            "nb_requetes": 30,
            "nb_succes": 30,
            "duree_murale_sec": 12.0,
            "latence_moyenne_ms_par_token": 60.0,
            "debit_moyen_par_user_tokens_s": 16.5,
            "debit_total_tokens_s": 480.0,
        },
    }
    bench_gptq = {
        "single_request_B1": {
            "latence_moyenne_ms_par_token": 10.0,
            "debit_total_tokens_s": 100.0,
        },
        "concurrent_batch": {
            "nb_requetes": 30,
            "nb_succes": 30,
            "duree_murale_sec": 5.0,
            "latence_moyenne_ms_par_token": 25.0,
            "debit_moyen_par_user_tokens_s": 40.0,
            "debit_total_tokens_s": 1200.0,
        },
    }

    md_path = tmp_path / "out" / "comparaison_bench.md"
    md = comparer_benchmarks(bench_fp16, bench_gptq, output_md_path=md_path)
    assert md_path.exists()
    assert "**2.50x**" in md
    assert "30/30" in md

    # Cas debit FP16 nul -> pas de ZeroDivisionError
    bench_fp16_zero = {
        "single_request_B1": {"latence_moyenne_ms_par_token": None, "debit_total_tokens_s": 0.0},
        "concurrent_batch": {
            "nb_requetes": 30, "nb_succes": 0, "duree_murale_sec": 1.0,
            "latence_moyenne_ms_par_token": None, "debit_moyen_par_user_tokens_s": 0.0, "debit_total_tokens_s": 0.0,
        },
    }
    md_zero = comparer_benchmarks(bench_fp16_zero, bench_gptq)
    assert "**—**" in md_zero


def test_charger_prompts_fichier_formats_et_bench_30_reel(tmp_path: Path) -> None:
    """Verifie la lecture de prompts depuis JSON (dict/str), TXT et le jeu reel bench_prompts_30.json."""
    f_json_dicts = tmp_path / "p1.json"
    f_json_dicts.write_text(
        json.dumps([{"prompt": "Prompt A"}, {"question": "Question B"}]),
        encoding="utf-8",
    )
    assert _charger_prompts_fichier(f_json_dicts) == ["Prompt A", "Question B"]

    f_txt = tmp_path / "p2.txt"
    f_txt.write_text("Ligne 1\n\nLigne 2\n", encoding="utf-8")
    assert _charger_prompts_fichier(f_txt) == ["Ligne 1", "Ligne 2"]

    bench_reel = ROOT_DIR / "brique2_serving" / "eval_datasets_gptq" / "bench_prompts_30.json"
    prompts_30 = _charger_prompts_fichier(bench_reel)
    assert len(prompts_30) == 30
    assert all(isinstance(p, str) and p.strip() for p in prompts_30)


def test_p95_nearest_rank_exact() -> None:
    """Verifie le rang exact nearest-rank P95 pour n=30 (29e valeur) et n=6 (6e valeur)."""
    from brique2_serving.bench_30req import _agreger_lot

    res_30 = [{"ok": True, "duree_sec": float(i), "completion_tokens": 10, "ms_par_token": 10.0, "tokens_par_sec": 100.0} for i in range(1, 31)]
    assert _agreger_lot(res_30, duree_murale_sec=30.0)["latence_p95_req_sec"] == 29.0

    res_6 = [{"ok": True, "duree_sec": float(i), "completion_tokens": 10, "ms_par_token": 10.0, "tokens_par_sec": 100.0} for i in range(1, 7)]
    assert _agreger_lot(res_6, duree_murale_sec=6.0)["latence_p95_req_sec"] == 6.0
