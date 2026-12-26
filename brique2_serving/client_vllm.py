"""Brique 2 (Etudiant 2.3) — SDK Client unique vers le serveur vLLM (Kaggle / Colab).

C'est le SEUL fichier que Brique 4 (Agent) et Brique 6 (Backend) importent pour
interroger le LLM :
    from brique2_serving.client_vllm import formulaire, demander

Fonctionnalites :
- Lecture automatique de `temperature` et `top_p` depuis `brique1_nlp/reglages.json`
  (avec repli sur les valeurs temporaires du guide tant que B1 n'a pas livre).
- Construction de la requete OpenAI-compatible avec `guided_json` si `schema_json`
  est fourni (indispensable pour la boucle ReAct de Brique 4).
- Authentification par header `Authorization: Bearer $CLE_ILIACODE` (refus HTTP 401
  si la cle est absente ou invalide).
- Support du mode normal (`stream=False` -> `str`) et du streaming SSE (`stream=True`
  -> generateur de morceaux de texte pour Brique 6).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Union

import httpx

import shared.config as shared_config

# Valeurs temporaires du guide Brique 2 (Section 3.3) utilisees si reglages.json
# est absent ou contient encore le stub `_todo`.
REGLAGES_DEFAUT: Dict[str, Dict[str, Any]] = {
    "fonction": {"temperature": 0.2, "top_p": 0.95, "max_tokens": 768},
    "tests": {"temperature": 0.6, "top_p": 0.95, "max_tokens": 768},
    "explication": {"temperature": 0.7, "top_p": 0.90, "max_tokens": 768},
    "agent_outil": {"temperature": 0.1, "top_p": 0.95, "max_tokens": 512},
}

DEFAULT_MODEL_NAME: str = os.getenv("ILIACODE_SERVED_MODEL", "moteur_darija_gptq")


class VLLMAuthError(PermissionError):
    """Erreur levee lorsque le serveur vLLM renvoie HTTP 401 (cle CLE_ILIACODE absente/invalide)."""


class VLLMRequestError(RuntimeError):
    """Erreur levee en cas d'echec HTTP ou de reponse invalide du serveur vLLM."""


def charger_reglages(reglages_path: Optional[Union[str, Path]] = None) -> Dict[str, Dict[str, Any]]:
    """Charge `brique1_nlp/reglages.json` et complete les cles manquantes par defaut."""
    default_reglages = getattr(shared_config, "REGLAGES_PATH", Path(__file__).resolve().parent.parent / "brique1_nlp" / "reglages.json")
    chemin = Path(reglages_path) if reglages_path else Path(default_reglages)
    reglages: Dict[str, Dict[str, Any]] = {k: dict(v) for k, v in REGLAGES_DEFAUT.items()}

    if chemin.exists():
        try:
            brut = json.loads(chemin.read_text(encoding="utf-8"))
            if isinstance(brut, dict):
                for cle in REGLAGES_DEFAUT:
                    entree = brut.get(cle)
                    if isinstance(entree, dict) and "temperature" in entree:
                        reglages[cle].update(entree)
        except (OSError, json.JSONDecodeError):
            pass

    return reglages


def formulaire(
    messages: Sequence[Dict[str, str]],
    type_demande: str = "explication",
    schema_json: Optional[Dict[str, Any]] = None,
    *,
    model: Optional[str] = None,
    max_tokens: Optional[int] = None,
    stream: bool = False,
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
    reglages_path: Optional[Union[str, Path]] = None,
    schema_name: str = "iliacode_schema",
) -> Dict[str, Any]:
    """Construit le payload JSON compatible OpenAI/vLLM pour `/v1/chat/completions`.

    Parametres
    ----------
    messages:
        Liste OpenAI de messages `[{"role": "system"|"user"|"assistant", "content": "..."}]`.
    type_demande:
        L'une des 4 cles de `brique1_nlp/reglages.json` :
        `"fonction"`, `"tests"`, `"explication"`, `"agent_outil"`.
    schema_json:
        JSON Schema optionnel pour activer la sortie JSON forcee via `response_format`
        (`type: "json_schema"` — standard OpenAI et vLLM moderne, remplace `guided_json`
        deprecie dans vLLM >= 0.12).
    """
    if not messages:
        raise ValueError("`messages` ne peut pas etre vide.")

    reglages = charger_reglages(reglages_path=reglages_path)
    if type_demande not in reglages:
        raise ValueError(
            f"type_demande inconnu : '{type_demande}'. Attendus : {sorted(reglages.keys())}"
        )

    cfg = reglages[type_demande]
    payload: Dict[str, Any] = {
        "model": model or DEFAULT_MODEL_NAME,
        "messages": [dict(m) for m in messages],
        "temperature": float(cfg["temperature"] if temperature is None else temperature),
        "top_p": float(cfg["top_p"] if top_p is None else top_p),
        "max_tokens": int(cfg.get("max_tokens", 768) if max_tokens is None else max_tokens),
        "stream": bool(stream),
    }

    if schema_json is not None:
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": schema_name,
                "schema": schema_json,
            },
        }

    return payload


def _construire_headers(api_key: Optional[str]) -> Dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def _normaliser_url_chat(url_vllm: str) -> str:
    base = url_vllm.rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    if base.endswith("/v1"):
        return f"{base}/chat/completions"
    return f"{base}/v1/chat/completions"


def _streamer_sse(
    endpoint: str,
    payload: Dict[str, Any],
    headers: Dict[str, str],
    timeout: float,
    client: Optional[httpx.Client] = None,
) -> Iterator[str]:
    """Lit un flux Server-Sent Events (SSE) OpenAI/vLLM et produit les morceaux de texte."""
    owns_client = client is None
    http_client = client or httpx.Client(timeout=timeout)
    try:
        with http_client.stream("POST", endpoint, json=payload, headers=headers) as response:
            if response.status_code == 401:
                raise VLLMAuthError(
                    "HTTP 401 Unauthorized : cle CLE_ILIACODE absente ou refusee par vLLM."
                )
            if response.status_code >= 400:
                detail = response.read().decode("utf-8", errors="replace")
                raise VLLMRequestError(f"Erreur vLLM HTTP {response.status_code} : {detail}")

            for ligne in response.iter_lines():
                if not ligne:
                    continue
                if isinstance(ligne, bytes):
                    ligne = ligne.decode("utf-8", errors="replace")
                if not ligne.startswith("data:"):
                    continue
                donnee = ligne[len("data:") :].strip()
                if donnee == "[DONE]":
                    break
                try:
                    evenement = json.loads(donnee)
                except json.JSONDecodeError:
                    continue
                choices = evenement.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                morceau = delta.get("content")
                if morceau:
                    yield morceau
    finally:
        if owns_client:
            http_client.close()


def demander(
    messages: Sequence[Dict[str, str]],
    type_demande: str = "explication",
    schema_json: Optional[Dict[str, Any]] = None,
    *,
    stream: bool = False,
    max_tokens: Optional[int] = None,
    model: Optional[str] = None,
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
    url_vllm: Optional[str] = None,
    api_key: Optional[str] = None,
    timeout: float = 120.0,
    reglages_path: Optional[Union[str, Path]] = None,
    client: Optional[httpx.Client] = None,
) -> Union[str, Iterator[str]]:
    """Envoie une requete au serveur vLLM (Kaggle/Colab) avec Bearer `$CLE_ILIACODE`.

    Retourne :
    - `str` si `stream=False` (texte genere complet),
    - `Iterator[str]` si `stream=True` (morceaux de texte en direct pour Brique 6).
    """
    base_url = url_vllm if url_vllm is not None else getattr(shared_config, "URL_COLAB_VLLM", "http://127.0.0.1:8000/v1")
    cle = api_key if api_key is not None else getattr(shared_config, "CLE_ILIACODE", "")
    endpoint = _normaliser_url_chat(base_url)

    payload = formulaire(
        messages=messages,
        type_demande=type_demande,
        schema_json=schema_json,
        model=model,
        max_tokens=max_tokens,
        stream=stream,
        temperature=temperature,
        top_p=top_p,
        reglages_path=reglages_path,
    )
    headers = _construire_headers(cle)

    if stream:
        return _streamer_sse(
            endpoint=endpoint,
            payload=payload,
            headers=headers,
            timeout=timeout,
            client=client,
        )

    owns_client = client is None
    http_client = client or httpx.Client(timeout=timeout)
    try:
        response = http_client.post(endpoint, json=payload, headers=headers)
    finally:
        if owns_client:
            http_client.close()

    if response.status_code == 401:
        raise VLLMAuthError(
            "HTTP 401 Unauthorized : cle CLE_ILIACODE absente ou refusee par le serveur vLLM."
        )
    if response.status_code >= 400:
        raise VLLMRequestError(
            f"Erreur serveur vLLM HTTP {response.status_code} : {response.text}"
        )

    data = response.json()
    choices = data.get("choices") or []
    if not choices:
        raise VLLMRequestError(f"Reponse vLLM sans champ 'choices' : {data}")
    message = choices[0].get("message") or {}
    return str(message.get("content", ""))


def verifier_sante_vllm(
    url_vllm: Optional[str] = None,
    api_key: Optional[str] = None,
    timeout: float = 10.0,
) -> Dict[str, Any]:
    """Interroge `/v1/models` avec la cle `CLE_ILIACODE` pour verifier que vLLM est joignable."""
    base_url = (url_vllm if url_vllm is not None else getattr(shared_config, "URL_COLAB_VLLM", "http://127.0.0.1:8000/v1")).rstrip("/")
    cle = api_key if api_key is not None else getattr(shared_config, "CLE_ILIACODE", "")
    models_url = f"{base_url}/models" if base_url.endswith("/v1") else f"{base_url}/v1/models"

    with httpx.Client(timeout=timeout) as http_client:
        resp = http_client.get(models_url, headers=_construire_headers(cle))

    if resp.status_code == 401:
        raise VLLMAuthError("HTTP 401 : cle CLE_ILIACODE refusee sur /v1/models.")
    resp.raise_for_status()
    return resp.json()


def verifier_refus_sans_cle(
    url_vllm: Optional[str] = None,
    timeout: float = 10.0,
) -> bool:
    """Verifie qu'un appel sans cle `CLE_ILIACODE` est bien rejete avec HTTP 401."""
    base_url = (url_vllm if url_vllm is not None else getattr(shared_config, "URL_COLAB_VLLM", "http://127.0.0.1:8000/v1")).rstrip("/")
    models_url = f"{base_url}/models" if base_url.endswith("/v1") else f"{base_url}/v1/models"

    with httpx.Client(timeout=timeout) as http_client:
        resp = http_client.get(models_url)
    return resp.status_code == 401
