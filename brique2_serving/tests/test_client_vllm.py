"""Tests pytest pour la Brique 2 (`brique2_serving/`).

Couvre :
- `client_vllm.py` : format de `formulaire()`, lecture de `reglages.json`, `guided_json`,
  refus HTTP 401 sans cle `CLE_ILIACODE`, mode normal et mode streaming SSE.
- `calibration_data.py` : jeux imbriques 128/192/256, exclusion de `deploiement/`,
  masquage automatique des secrets.
- `quantize_gptq.py` & `compare_perplexity.py` : calcul des deltas de perplexite,
  estimation VRAM par `group_size` (-1 toute la ligne vs 256/128/64/32) et selection
  automatique du `group_size` optimal.
- Integrite JSON de `config_brique2.json` et des notebooks Kaggle `.ipynb`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import httpx
import pytest

from brique2_serving.calibration_data import (
    CALIBRATION_SIZES,
    construire_jeux_calibration,
    nettoyer_secrets,
)
from brique2_serving.client_vllm import (
    VLLMAuthError,
    charger_reglages,
    demander,
    formulaire,
)
from brique2_serving.compare_perplexity import comparer_resultats, generer_rapport_markdown
from brique2_serving.quantize_gptq import (
    estimer_taille_modele_go,
    selectionner_group_size_optimal,
    verifier_compatibilite_vllm,
)

ROOT_DIR = Path(__file__).resolve().parent.parent.parent


# ---------------------------------------------------------------------------
# 1. Tests client_vllm.py (Etudiant 2.3)
# ---------------------------------------------------------------------------


def test_lecture_reglages_json_quatre_types(tmp_path: Path) -> None:
    fichier = tmp_path / "reglages.json"
    fichier.write_text(
        json.dumps(
            {
                "fonction": {"temperature": 0.15, "top_p": 0.92},
                "tests": {"temperature": 0.55, "top_p": 0.95},
                "explication": {"temperature": 0.72, "top_p": 0.88},
                "agent_outil": {"temperature": 0.05, "top_p": 0.95},
            }
        ),
        encoding="utf-8",
    )

    reglages = charger_reglages(reglages_path=fichier)
    assert set(reglages.keys()) == {"fonction", "tests", "explication", "agent_outil"}
    assert reglages["fonction"]["temperature"] == pytest.approx(0.15)
    assert reglages["agent_outil"]["temperature"] == pytest.approx(0.05)


def test_formulaire_format_et_guided_json(tmp_path: Path) -> None:
    schema_agent = {
        "type": "object",
        "properties": {"type": {"type": "string"}, "texte": {"type": "string"}},
        "required": ["type", "texte"],
    }
    msgs = [{"role": "user", "content": "Analyse la fonction."}]

    payload_simple = formulaire(msgs, type_demande="fonction")
    assert payload_simple["messages"] == msgs
    assert payload_simple["temperature"] == pytest.approx(0.2)
    assert payload_simple["top_p"] == pytest.approx(0.95)
    assert "response_format" not in payload_simple

    payload_json = formulaire(msgs, type_demande="agent_outil", schema_json=schema_agent)
    assert payload_json["temperature"] == pytest.approx(0.1)
    assert payload_json["response_format"]["type"] == "json_schema"
    assert payload_json["response_format"]["json_schema"]["schema"] == schema_agent


def test_formulaire_type_demande_inconnu() -> None:
    with pytest.raises(ValueError):
        formulaire([{"role": "user", "content": "test"}], type_demande="inconnu")


def _creer_mock_client(cle_attendue: str = "secret-iliacode-2026") -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        auth = request.headers.get("Authorization")
        if auth != f"Bearer {cle_attendue}":
            return httpx.Response(401, json={"error": "Unauthorized"})

        body = json.loads(request.content.decode("utf-8"))
        if body.get("stream"):
            sse = (
                'data: {"choices":[{"delta":{"content":"Bonjour "}}]}\n\n'
                'data: {"choices":[{"delta":{"content":"ILIACode!"}}]}\n\n'
                "data: [DONE]\n\n"
            )
            return httpx.Response(200, content=sse.encode("utf-8"), headers={"content-type": "text/event-stream"})

        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": "Reponse valide vLLM"}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 4},
            },
        )

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_demander_refus_401_sans_cle() -> None:
    with _creer_mock_client() as mock_client:
        with pytest.raises(VLLMAuthError):
            demander(
                messages=[{"role": "user", "content": "Salut"}],
                type_demande="explication",
                url_vllm="http://mock-vllm.local/v1",
                api_key="",
                client=mock_client,
            )


def test_demander_authentifie_normal_et_streaming() -> None:
    with _creer_mock_client("cle-valide") as mock_client:
        texte = demander(
            messages=[{"role": "user", "content": "Explique GPTQ"}],
            type_demande="explication",
            url_vllm="http://mock-vllm.local/v1",
            api_key="cle-valide",
            stream=False,
            client=mock_client,
        )
        assert texte == "Reponse valide vLLM"

        flux = demander(
            messages=[{"role": "user", "content": "Stream test"}],
            type_demande="explication",
            url_vllm="http://mock-vllm.local/v1",
            api_key="cle-valide",
            stream=True,
            client=mock_client,
        )
        assert "".join(list(flux)) == "Bonjour ILIACode!"


# ---------------------------------------------------------------------------
# 2. Tests calibration_data.py (Etudiant 2.1 — 128 / 192 / 256 sans B3 code en dur)
# ---------------------------------------------------------------------------


def test_masquage_secrets_calibration() -> None:
    brut = "CLE_ILIACODE=super_secret_token_12345 et hf-abcdefghijkl123456"
    propre, nb = nettoyer_secrets(brut)
    assert nb >= 1
    assert "super_secret_token_12345" not in propre
    assert "[SECRET_MASQUE]" in propre


def test_jeux_calibration_128_192_256_imbriques_et_exclusion_deploiement(tmp_path: Path) -> None:
    # Cree un faux dossier temporaire simulant le futur depot B3 (uniquement dans tmp_path)
    (tmp_path / "code").mkdir()
    (tmp_path / "docs").mkdir()
    (tmp_path / "deploiement").mkdir()

    # Fichier confidentiel qui doit etre exclu de la calibration
    (tmp_path / "deploiement" / "acces_prod.md").write_text(
        "MOT_DE_PASSE_PROD_CONFIDENTIEL_NE_PAS_INCLURE " * 20,
        encoding="utf-8",
    )

    for i in range(150):
        (tmp_path / "code" / f"mod_{i:03d}.py").write_text(
            f"def calculer_score_{i}(x: int) -> int:\n"
            f"    \"\"\"Fonction exemple {i} pour verifier le decoupage calibration.\"\"\"\n"
            f"    return (x + {i}) * 2\n",
            encoding="utf-8",
        )
    for i in range(130):
        (tmp_path / "docs" / f"doc_{i:03d}.md").write_text(
            f"# Documentation module {i}\n"
            f"Explication technique du traitement numero {i} avec API_KEY=sk-secretkeyvalue{i:04d}9999.\n",
            encoding="utf-8",
        )

    jeux = construire_jeux_calibration(
        source=tmp_path,
        tailles=CALIBRATION_SIZES,
        seed=42,
        format_sortie="text",
        save_dir=tmp_path / "out_splits",
    )

    assert len(jeux[128]) == 128
    assert len(jeux[192]) == 192
    assert len(jeux[256]) == 256

    # Propriete stricte d'inclusion pour une comparaison scientifique 128 vs 192 vs 256
    assert jeux[192][:128] == jeux[128]
    assert jeux[256][:192] == jeux[192]

    # Verification d'absence totale du dossier deploiement/ et des secrets bruts
    for extrait in jeux[256]:
        assert "MOT_DE_PASSE_PROD_CONFIDENTIEL" not in extrait
        assert "sk-secretkeyvalue" not in extrait

    assert (tmp_path / "out_splits" / "calibration_128.jsonl").exists()
    assert (tmp_path / "out_splits" / "calibration_192.jsonl").exists()
    assert (tmp_path / "out_splits" / "calibration_256.jsonl").exists()


# ---------------------------------------------------------------------------
# 3. Tests quantize_gptq.py & compare_perplexity.py (group_size optimal & PPL)
# ---------------------------------------------------------------------------


def test_estimation_taille_modele_selon_group_size() -> None:
    t_row = estimer_taille_modele_go(-1)
    t_256 = estimer_taille_modele_go(256)
    t_128 = estimer_taille_modele_go(128)
    t_64 = estimer_taille_modele_go(64)
    t_32 = estimer_taille_modele_go(32)

    assert t_row < t_256 < t_128 < t_64 < t_32
    # Verification coherence avec Calculs_Detailles_Tokens_KV_Cache_Dimensionnement_L4.pdf (~5.5 Go a gs=128)
    assert 5.3 <= t_128 <= 5.8


def test_comparaison_perplexite_et_selection_group_size_optimal() -> None:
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


# ---------------------------------------------------------------------------
# 4. Tests d'integrite des configurations et notebooks Kaggle
# ---------------------------------------------------------------------------


def test_fichiers_config_et_notebooks_valides() -> None:
    cfg = json.loads((ROOT_DIR / "brique2_serving" / "config_brique2.json").read_text(encoding="utf-8"))
    assert cfg["calibration"]["tailles_a_tester"] == [128, 192, 256]
    assert -1 in cfg["gptq"]["group_sizes_a_tester"]
    assert 128 in cfg["gptq"]["group_sizes_a_tester"]

    for nb_name in ("launch_vllm.ipynb", "launch_vllm_kaggle.ipynb", "kaggle_gptq_experiments.ipynb"):
        nb_path = ROOT_DIR / "brique2_serving" / nb_name
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4
        assert len(nb["cells"]) >= 5
