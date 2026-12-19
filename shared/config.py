"""Configuration partagee pour le projet ILIACode (compatible PC local & Kaggle).

Lit les variables d'environnement (.env local ou Kaggle Secrets) et centralise
les chemins communs entre les briques.
"""

from __future__ import annotations

import os
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


def _get_secret(key: str, default: str = "") -> str:
    """Recupere une variable depuis l'environnement ou Kaggle Secrets si disponible."""
    value = os.getenv(key)
    if value:
        return value
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore

        secret = UserSecretsClient().get_secret(key)
        if secret:
            return secret
    except Exception:
        pass
    return default


IS_KAGGLE: bool = Path("/kaggle/working").exists()

BASE_DIR: Path = Path(__file__).resolve().parent.parent
DEPOT_DIR: Path = Path(
    os.getenv("ILIACODE_DEPOT_DIR", str(BASE_DIR / "brique3_rag" / "depot_entreprise"))
)
ACL_POLICY_PATH: Path = BASE_DIR / "brique3_rag" / "acl_policy.json"
REGLAGES_PATH: Path = Path(
    os.getenv("ILIACODE_REGLAGES_PATH", str(BASE_DIR / "brique1_nlp" / "reglages.json"))
)
BRIQUE2_CONFIG_PATH: Path = BASE_DIR / "brique2_serving" / "config_brique2.json"

LOGS_DIR: Path = BASE_DIR / "brique6_platform" / "backend" / "logs"
SESSIONS_DIR: Path = LOGS_DIR / "sessions"
RESULTS_EVAL_PATH: Path = BASE_DIR / "brique5_sec_eval" / "results" / "metrics_eval.json"
RESULTS_SEC_PATH: Path = BASE_DIR / "brique5_sec_eval" / "results" / "metrics_security.json"

# Repertoires de travail adaptes a Kaggle (evite la saturation de /kaggle/working)
WORK_DIR: Path = Path("/kaggle/working") if IS_KAGGLE else (BASE_DIR / "brique2_serving" / "outputs")
TMP_DIR: Path = Path("/kaggle/tmp") if IS_KAGGLE else (BASE_DIR / "brique2_serving" / "tmp_experiments")

CLE_ILIACODE: str = _get_secret("CLE_ILIACODE", "")
URL_COLAB_VLLM: str = _get_secret("URL_COLAB_VLLM", "http://127.0.0.1:8000/v1")
HF_TOKEN: str = _get_secret("HF_TOKEN", "")

# Interrupteur pour travailler en parallele (True = fausses reponses, False = vraies briques)
USE_MOCKS: bool = os.getenv("USE_MOCKS", "False").lower() in ("1", "true", "yes")
