"""Tests unitaires du client vLLM."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from brique2_serving.client_vllm import (
    VLLMAuthError,
    charger_reglages,
    demander,
    formulaire,
)


def test_lecture_reglages_json_quatre_types(tmp_path: Path) -> None:
    """Verifie le chargement des quatre profils depuis un JSON temporaire et la prise en compte de leurs valeurs personnalisees."""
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
    """Verifie les champs du payload standard et la structure response_format JSON Schema pour agent_outil."""
    schema_agent = {
        "type": "object",
        "properties": {"type": {"type": "string"}, "texte": {"type": "string"}},
        "required": ["type", "texte"],
    }
    msgs = [{"role": "user", "content": "Analyse la fonction."}]

    reglages_actifs = charger_reglages()
    payload_simple = formulaire(msgs, type_demande="fonction")
    assert payload_simple["messages"] == msgs
    assert payload_simple["temperature"] == pytest.approx(reglages_actifs["fonction"]["temperature"])
    assert payload_simple["top_p"] == pytest.approx(reglages_actifs["fonction"]["top_p"])
    assert "response_format" not in payload_simple

    payload_json = formulaire(msgs, type_demande="agent_outil", schema_json=schema_agent)
    assert payload_json["temperature"] == pytest.approx(reglages_actifs["agent_outil"]["temperature"])
    assert payload_json["response_format"]["type"] == "json_schema"
    assert payload_json["response_format"]["json_schema"]["schema"] == schema_agent


def test_formulaire_type_demande_inconnu() -> None:
    """Verifie qu un type de demande inconnu est rejete avec ValueError."""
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
    """Verifie qu un HTTP 401 simule est transforme en VLLMAuthError quand la cle est absente."""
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
    """Verifie le texte complet en mode normal et les fragments attendus en mode SSE."""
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
