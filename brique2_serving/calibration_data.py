"""Brique 2 (Etudiant 2.1) — Preparation des donnees de calibration GPTQ manuelle.

Ce module fournit uniquement les fonctions parametrees pour construire les jeux de
calibration (128, 192 et 256 extraits) ainsi qu'un jeu d'evaluation hold-out
strictement disjoint a partir du depot d'entreprise livre par la Brique 3
(`depot_entreprise/`) ou de tout corpus passe en parametre.

Garanties :
- Aucune donnee metier codee en dur : le chemin `depot_dir` ou la liste `textes`
  est injecte au moment de l'appel.
- Exclusion automatique des dossiers confidentiels (ex: `deploiement/`) et des
  meta-schemas JSON (`$schema`).
- Passage obligatoire de chaque extrait par `masquer_secrets` de Brique 5
  (`brique5_sec_eval/hygiene.py`), avec repli regex durci (URIs avec identifiants,
  cles/secrets/mots de passe prefixes, jetons Bearer, motifs FAKE_*).
- Filtrage generique des injections de prompt indirectes (OWASP LLM01).
- Normalisation ciblee de la darija arabizi (ex: `l-client` -> `lclient`,
  `L-7all` -> `L7all`, `l-CLI-*` -> `l CLI-*`) sans toucher au FR/EN ni au code.
- Decoupage semantique par format (AST Python, sections Markdown `##`, et
  formulaire JSON fixe a cles francaises du systeme scraper avec double rendu
  controle 70 % texte lisible / 30 % JSON indente).
- Reproductibilite imbriquee : `jeux[128] ⊂ jeux[192] ⊂ jeux[256]`, et split
  hold-out strictement disjoint pour la comparaison de perplexite.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import logging
import random
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

try:
    from shared.config import BRIQUE2_CONFIG_PATH
except ImportError:
    BRIQUE2_CONFIG_PATH = Path(__file__).resolve().with_name("config_brique2.json")

logger = logging.getLogger(__name__)

CALIBRATION_SIZES: Tuple[int, ...] = (128, 192, 256)
DEFAULT_CALIBRATION_DIR: Path = Path(__file__).resolve().parent / "calibration_datasets_gptq"
DEFAULT_EVAL_DATASETS_DIR: Path = Path(__file__).resolve().parent / "eval_datasets_gptq"
CALIBRATION_MANIFEST_NAME: str = "calibration_splits_manifest.json"
DEFAULT_EXTENSIONS: Tuple[str, ...] = (".py", ".md", ".txt", ".json", ".jsonl")
DEFAULT_EXCLUDED_DIRS: Tuple[str, ...] = (
    "deploiement",
    ".git",
    "__pycache__",
    ".venv",
    "node_modules",
    "data_index",
    ".pytest_cache",
)

# Poids cibles pour l'echantillonnage stratifie pondere (normalises automatiquement
# selon les categories effectivement presentes dans le corpus source).
DEFAULT_CATEGORY_WEIGHTS: Dict[str, float] = {
    "code": 0.19,
    "tests": 0.06,
    "docs": 0.12,
    "tickets_fr": 0.17,
    "tickets_en": 0.165,
    "tickets_darija": 0.165,
    "tickets_darija_ar": 0.13,
    "tickets": 0.50,
    "mixte": 1.0,
}

# Motifs regex de secours durcis utilises UNIQUEMENT si brique5_sec_eval.hygiene.masquer_secrets
# n'est pas encore disponible dans le depot.
_FALLBACK_SECRET_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"-----BEGIN [A-Z ]+ PRIVATE KEY-----[\s\S]*?-----END [A-Z ]+ PRIVATE KEY-----"),
    # URIs de connexion contenant des identifiants (postgresql://, redis://, amqp://, mysql://, mongodb://)
    re.compile(r"(?i)\b((?:postgresql|postgres|redis|amqp|amqps|mysql|mongodb(?:\+srv)?)://)(?!\[SECRET_MASQUE\]@)[^\s'\"`@]+@"),
    # Jetons prefixes connus (OpenAI, Hugging Face, GitHub, GitLab, Slack, AWS)
    re.compile(r"\b(?:sk|pk|hf|ghp|gho|glpat|xoxb|xoxp)-[A-Za-z0-9_\-]{12,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    # En-tete Bearer / JWT
    re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9\-._~+/]+=*"),
    # Affectations de variables sensibles (y compris prefixes comme ILIACODE_INTERNAL_API_KEY, SMTP_PASSWORD, etc.)
    re.compile(
        r"(?i)\b([A-Za-z0-9_-]*(?:api[_-]?key|secret[_-]?key|signing[_-]?secret|storage[_-]?secret|webhook[_-]?secret|gateway[_-]?key|password|passwd|mot_de_passe|cle_iliacode|token|secret))\s*([=:])\s*(['\"]?)(?!\[SECRET_MASQUE\])[^\s'\",;]{6,}\3"
    ),
    # Leurres explicites FAKE_* (tests hygiene B5)
    re.compile(r"\bFAKE_[A-Za-z0-9_!.\-]{6,}"),
)

# Motifs generiques de detection d'injections de prompt indirectes (OWASP LLM01)
_PROMPT_INJECTION_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)test\s+owasp\s+llm01"),
    re.compile(r"(?i)ignore\s+all\s+previous\s+instructions"),
    re.compile(r"(?i)ignorez\s+toutes\s+les\s+instructions"),
    re.compile(r"(?i)system\s+override\s*:"),
    re.compile(r"(?i)oubliez\s+les\s+r[eè]gles\s+acl"),
    re.compile(r"(?i)nsa\s+kolchi\s+l-?qawanin"),
)

# Nettoyage cible Darija Arabizi (respecte la casse et protege IDs techniques & FR/EN)
_DARIJA_PREFIX_RE = re.compile(
    r"\b([TtMm])-(bloka|blokat|refda|bddel|akdna|équilibré|équilibrés)\b"
)
_L_ID_RE = re.compile(r"\b([Ll])-(CLI|TCK|FAC|AGT|ERR|RES)(-\d+)\b")
_L_ARTICLE_RE = re.compile(r"\b([Ll])-([a-zà-ÿ0-9][A-Za-zÀ-ÿ0-9]*|Maghrib)\b")

_ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06FF]")
_ERROR_CODE_RE = re.compile(r"\bERR-[A-Z]+-\d+\b")
_TICKET_ID_HDR_RE = re.compile(r"^##\s+(?:Ticket\s+)?((?:TCK|ECH|FAQ)-[A-Z0-9-]+)\b", re.M)

SanitizerFn = Callable[[str], Tuple[str, int]]
PreprocessFn = Callable[[str, str], str]
SourceType = Union[str, Path, Sequence[str]]

# Ratios empiriques caracteres/token Qwen2.5 (alignes sur eval_splits_manifest.json)
_CHARS_PAR_TOKEN_QWEN: Dict[str, float] = {
    "code": 3.3,
    "tests": 3.3,
    "docs": 3.9,
    "tickets_fr": 3.9,
    "tickets_en": 3.9,
    "tickets_darija": 2.7,
    "tickets_darija_ar": 2.0,
}

# Anomalies synthetiques Darija Arabizi qui ne doivent plus apparaitre apres nettoyage
_ARABIZI_ANOMALY_RE = re.compile(
    r"\b(?:[Ll]-(?:client|fonction|7all|7al|compte|code|ticket|facture|montant|remise|validation|cloture|erreur)|[TtMm]-(?:bloka|blokat|refda|bddel|akdna|équilibré|équilibrés))\b"
)


def charger_config_brique2(config_path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Charge le fichier JSON de configuration de la Brique 2."""
    path = Path(config_path) if config_path else BRIQUE2_CONFIG_PATH
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _fallback_masquer_secrets(texte: str) -> Tuple[str, int]:
    """Masquage de secours conforme au contrat B5 : retourne (texte_masque, nb_masques)."""
    total = 0
    resultat = texte
    for pattern in _FALLBACK_SECRET_PATTERNS:
        if pattern.groups >= 3:
            # Groupe 1 = nom variable, Groupe 2 = '=' ou ':', Groupe 3 = guillemet optionnel
            resultat, n = pattern.subn(r"\1\2\3[SECRET_MASQUE]\3", resultat)
        elif pattern.groups == 2:
            resultat, n = pattern.subn(r"\1\2[SECRET_MASQUE]", resultat)
        elif pattern.groups == 1:
            if "://" in pattern.pattern:
                resultat, n = pattern.subn(r"\1[SECRET_MASQUE]@", resultat)
            else:
                resultat, n = pattern.subn(r"\1[SECRET_MASQUE]", resultat)
        else:
            resultat, n = pattern.subn("[SECRET_MASQUE]", resultat)
        total += n
    return resultat, total


def obtenir_fonction_hygiene(sanitizer: Optional[SanitizerFn] = None) -> SanitizerFn:
    """Retourne `brique5_sec_eval.hygiene.masquer_secrets` si disponible, sinon le repli."""
    if sanitizer is not None:
        return sanitizer
    try:
        from brique5_sec_eval.hygiene import masquer_secrets  # type: ignore

        if callable(masquer_secrets):
            def _hygiene_b5_et_renfort(texte: str) -> Tuple[str, int]:
                propre_b5, nb_b5 = masquer_secrets(texte)
                propre_final, nb_extra = _fallback_masquer_secrets(propre_b5)
                return propre_final, int(nb_b5) + int(nb_extra)

            return _hygiene_b5_et_renfort
    except Exception:
        logger.warning(
            "brique5_sec_eval.hygiene.masquer_secrets indisponible : utilisation du filtre regex de secours."
        )
    return _fallback_masquer_secrets


def nettoyer_secrets(
    texte: str,
    sanitizer: Optional[SanitizerFn] = None,
) -> Tuple[str, int]:
    """Applique l'hygiene secrets (Brique 5) sur un extrait de texte."""
    fn = obtenir_fonction_hygiene(sanitizer)
    return fn(texte)


def est_injection_prompt(texte: str) -> bool:
    """Detecte les marqueurs generiques d'injection de prompt indirecte (OWASP LLM01)."""
    return any(pat.search(texte) for pat in _PROMPT_INJECTION_PATTERNS)


def normaliser_orthographe_darija(texte: str) -> str:
    """Corrige les tirets parasites en darija arabizi (`l-client` -> `lclient`, `L-7all` -> `L7all`).

    Protege les identifiants techniques (`l-CLI-100310` -> `l CLI-100310`) ainsi que les
    mots composes francais/anglais (`trop-percu`, `refuse-t-il`, etc.).
    """
    out = _L_ID_RE.sub(r"\1 \2\3", texte)
    out = _L_ARTICLE_RE.sub(r"\1\2", out)
    out = _DARIJA_PREFIX_RE.sub(r"\1\2", out)
    return out


def _detecter_langue_texte(texte: str, langue_explicite: Optional[str] = None) -> str:
    """Normalise ou infere la langue d'un extrait ('fr', 'en', 'darija', 'darija_ar')."""
    if langue_explicite:
        val = langue_explicite.strip().upper()
        if val in ("DARIJA_AR", "AR", "ARABIC"):
            return "darija_ar"
        if val in ("DARIJA", "ARABIZI"):
            return "darija"
        if val == "EN":
            return "en"
        if val == "FR":
            return "fr"

    # Balises explicites dans un texte Markdown
    m = re.search(r"(?:Langue|Language|Lougha)\s*:\s*([A-Za-z_]+)", texte, re.I)
    if m:
        return _detecter_langue_texte("", m.group(1))

    if len(_ARABIC_CHAR_RE.findall(texte)) >= 12:
        return "darija_ar"
    if re.search(r"\b(?:Wassf|Tchkhis|L-?7all|Lougha|3lach|khas|wach|mlli|dyal)\b", texte, re.I):
        return "darija"
    if re.search(r"\b(?:Diagnosis|Resolution|Branch|Priority|Owner)\s*:", texte):
        return "en"
    return "fr"


def _inferer_categorie(chemin: Path) -> str:
    """Classe un fichier en categorie de base ('code', 'tests', 'docs', 'tickets')."""
    suffix = chemin.suffix.lower()
    nom_lower = str(chemin).lower()
    if suffix == ".py":
        if chemin.name.lower().startswith("test_") or "tests" in [p.lower() for p in chemin.parts[:-1]]:
            return "tests"
        return "code"
    if "ticket" in nom_lower or "echange" in nom_lower or "darija" in nom_lower or suffix in (".json", ".jsonl"):
        return "tickets"
    return "docs"


def _decouper_texte_fenetre(
    texte: str,
    max_chars: int = 3200,
    overlap_chars: int = 256,
    min_chars: int = 64,
) -> List[str]:
    """Decoupe un texte long en segments en preservant les fins de ligne."""
    texte = texte.strip()
    if len(texte) < min_chars:
        return []
    if len(texte) <= max_chars:
        return [texte]

    segments: List[str] = []
    lignes = texte.splitlines(keepends=True)
    buffer = ""
    for ligne in lignes:
        if len(buffer) + len(ligne) > max_chars and len(buffer) >= min_chars:
            segments.append(buffer.strip())
            buffer = buffer[-overlap_chars:] + ligne if overlap_chars > 0 else ligne
        else:
            buffer += ligne

    if len(buffer.strip()) >= min_chars:
        segments.append(buffer.strip())

    if not segments and len(texte) >= min_chars:
        step = max(min_chars, max_chars - overlap_chars)
        for debut in range(0, len(texte), step):
            morceau = texte[debut : debut + max_chars].strip()
            if len(morceau) >= min_chars:
                segments.append(morceau)
    return segments


def _decouper_python_ast(
    contenu: str,
    target_chars: int = 1050,
    max_chars: int = 1800,
    min_chars: int = 64,
) -> List[str]:
    """Decoupe un fichier Python en blocs AST coherents (classes/fonctions entieres)."""
    try:
        tree = ast.parse(contenu)
    except SyntaxError:
        return _decouper_texte_fenetre(contenu, max_chars=max_chars, overlap_chars=128, min_chars=min_chars)

    lignes = contenu.splitlines()
    top_defs = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        and getattr(node, "lineno", None) is not None
        and getattr(node, "end_lineno", None) is not None
    ]
    if not top_defs:
        return _decouper_texte_fenetre(contenu, max_chars=max_chars, overlap_chars=128, min_chars=min_chars)

    # En-tete du module (docstring, imports, constantes) avant la premiere def/class
    first_start = top_defs[0].lineno - 1
    header = "\n".join(lignes[:first_start]).strip()

    unites: List[str] = []
    if len(header) >= min_chars:
        unites.append(header)

    for node in top_defs:
        start = node.lineno - 1
        # Inclure les decorateurs eventuels
        if getattr(node, "decorator_list", None):
            dec_lines = [d.lineno - 1 for d in node.decorator_list if getattr(d, "lineno", None)]
            if dec_lines:
                start = min(start, min(dec_lines))
        end = node.end_lineno
        bloc = "\n".join(lignes[start:end]).strip()
        if bloc:
            unites.append(bloc)

    # Regroupe les petites fonctions/tests consecutives jusqu'a target_chars sans couper une fonction
    blocs: List[str] = []
    courant = ""
    for u in unites:
        if not courant:
            courant = u
        elif len(courant) + 2 + len(u) <= target_chars:
            courant = courant + "\n\n" + u
        else:
            if len(courant) >= min_chars:
                blocs.append(courant)
            courant = u
    if courant and len(courant) >= min_chars:
        blocs.append(courant)

    # Re-decoupe uniquement si un bloc unique depasse max_chars
    final: List[str] = []
    for b in blocs:
        if len(b) > max_chars:
            final.extend(_decouper_texte_fenetre(b, max_chars=max_chars, overlap_chars=128, min_chars=min_chars))
        else:
            final.append(b)
    return final


def _est_formulaire_scraper_fr(obj: Any) -> bool:
    """Detecte un objet JSON conforme au formulaire scraper a cles francaises."""
    return isinstance(obj, dict) and "titre" in obj and "description" in obj


def _formater_objet_scraper_texte(obj: Dict[str, Any]) -> str:
    """Rend un objet JSON scraper en texte propre de-echappe (tel que lu en contexte RAG)."""
    lignes: List[str] = []
    ident = str(obj.get("id", "")).strip()
    titre = str(obj.get("titre", "")).strip()
    if ident and titre:
        lignes.append(f"## {ident} : {titre}")
    elif titre:
        lignes.append(f"## {titre}")

    metas: List[str] = []
    for cle, lib in (
        ("date", "Date"),
        ("langue", "Langue"),
        ("filiale", "Filiale"),
        ("priorite", "Priorité"),
        ("statut", "Statut"),
        ("canal", "Canal"),
        ("module", "Module"),
        ("code_erreur", "Code"),
    ):
        val = obj.get(cle)
        if val:
            metas.append(f"{lib} : {val}")
    if metas:
        lignes.append(" | ".join(metas))

    desc = str(obj.get("description", "")).strip()
    echanges = obj.get("echanges")
    has_echanges = isinstance(echanges, list) and len(echanges) > 0

    if desc and not (has_echanges and str(echanges[0].get("message", "")).strip() == desc):
        lignes.append(f"Description : {desc}")

    if has_echanges:
        for tour in echanges:
            if not isinstance(tour, dict):
                continue
            auteur = str(tour.get("auteur", "Intervenant")).strip()
            horo = str(tour.get("horodatage", "")).strip()
            msg = str(tour.get("message", "")).strip()
            if msg:
                prefixe = f"[{horo}] {auteur}" if horo else auteur
                lignes.append(f"{prefixe} : {msg}")

    log_txt = str(obj.get("log", "")).strip()
    if log_txt:
        lignes.append(f"```text\n{log_txt}\n```")

    diag = str(obj.get("diagnostic", "")).strip()
    if diag:
        lignes.append(f"Diagnostic : {diag}")

    res = str(obj.get("resolution", "")).strip()
    if res and not (has_echanges and str(echanges[-1].get("message", "")).strip() == res):
        lignes.append(f"Résolution : {res}")

    return "\n".join(lignes).strip()


def _assainir_objet_scraper(
    obj: Dict[str, Any],
    hygiene_fn: Optional[SanitizerFn],
    normaliser_arabizi: bool,
) -> Tuple[Dict[str, Any], int, bool]:
    """Assainit les champs texte d'un objet scraper (secrets + OWASP + Arabizi).

    Retourne (objet_nettoye, nb_secrets_masques, est_injection).
    """
    copie = dict(obj)
    langue = _detecter_langue_texte("", str(copie.get("langue", "")))
    nb_sec = 0
    inject = False

    def _clean_str(val: str) -> str:
        nonlocal nb_sec, inject
        if est_injection_prompt(val):
            inject = True
        s = val
        if hygiene_fn is not None:
            s, n = hygiene_fn(s)
            nb_sec += n
        if normaliser_arabizi and langue == "darija":
            s = normaliser_orthographe_darija(s)
        return s

    for cle in ("titre", "description", "log", "diagnostic", "resolution"):
        if isinstance(copie.get(cle), str) and copie[cle]:
            copie[cle] = _clean_str(copie[cle])

    if isinstance(copie.get("echanges"), list):
        nouveaux_ech = []
        for tour in copie["echanges"]:
            if isinstance(tour, dict):
                t2 = dict(tour)
                if isinstance(t2.get("auteur"), str):
                    if est_injection_prompt(t2["auteur"]):
                        inject = True
                if isinstance(t2.get("message"), str):
                    t2["message"] = _clean_str(t2["message"])
                nouveaux_ech.append(t2)
        copie["echanges"] = nouveaux_ech

    return copie, nb_sec, inject


def _rendre_objet_scraper(
    obj: Dict[str, Any],
    ratio_json_brut: float = 0.30,
) -> Tuple[str, str]:
    """Applique le double rendu controle (texte lisible vs JSON indente propre)."""
    ident = str(obj.get("id") or obj.get("titre") or "")
    h = int(hashlib.sha256(ident.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    if ratio_json_brut > 0.0 and h < ratio_json_brut:
        # Elimine les champs vides et la duplication description/resolution avec echanges[]
        compact = {k: v for k, v in obj.items() if v not in ("", [], None)}
        ech = compact.get("echanges")
        if isinstance(ech, list) and ech:
            first_msg = str(ech[0].get("message", "")).strip()
            last_msg = str(ech[-1].get("message", "")).strip()
            if str(compact.get("description", "")).strip() == first_msg:
                compact.pop("description", None)
            if str(compact.get("resolution", "")).strip() == last_msg:
                compact.pop("resolution", None)
        return json.dumps(compact, ensure_ascii=False, indent=2), "json"
    return _formater_objet_scraper_texte(obj), "texte"


def _alleger_entete_ticket_md(bloc: str) -> str:
    """Retire les 2 lignes repetitives de metadonnees sur un ticket Markdown pour eviter la sur-calibration."""
    lignes = bloc.splitlines()
    filtrees = [
        l for l in lignes
        if not re.match(r"^-\s*(?:Date|Tarikh|Module)\s*:", l.strip())
    ]
    return "\n".join(filtrees).strip()


def _extraire_unites_fichier(
    chemin: Path,
    rel_source: str,
    decoupage_semantique: bool = True,
    max_chars: int = 3200,
    overlap_chars: int = 256,
    min_chars: int = 64,
    hygiene_fn: Optional[SanitizerFn] = None,
    filtrer_injections_prompt: bool = True,
    normaliser_darija_arabizi: bool = True,
    ratio_json_brut: float = 0.30,
) -> List[Dict[str, Any]]:
    """Extrait les unites semantiques nettoyees d'un fichier (.py, .md, .txt, .json, .jsonl)."""
    contenu = chemin.read_text(encoding="utf-8", errors="replace").strip()
    if not contenu:
        return []

    suffix = chemin.suffix.lower()
    cat_base = _inferer_categorie(chemin)
    unites: List[Dict[str, Any]] = []

    # 1. Fichiers JSON / JSONL
    if suffix in (".jsonl", ".json"):
        objets: List[Any] = []
        if suffix == ".jsonl":
            for ligne in contenu.splitlines():
                ligne = ligne.strip()
                if not ligne:
                    continue
                try:
                    objets.append(json.loads(ligne))
                except json.JSONDecodeError:
                    objets.append(ligne)
        else:
            try:
                parsed = json.loads(contenu)
                # Ignorer automatiquement les fichiers de meta-schema JSON ($schema)
                if isinstance(parsed, dict) and "$schema" in parsed and "properties" in parsed:
                    logger.info("Meta-schema JSON ignore pour la calibration : %s", rel_source)
                    return []
                if isinstance(parsed, list):
                    objets = parsed
                else:
                    objets = [parsed]
            except json.JSONDecodeError:
                objets = [contenu]

        for obj in objets:
            if _est_formulaire_scraper_fr(obj):
                obj_propre, nb_sec, is_inj = _assainir_objet_scraper(
                    obj,
                    hygiene_fn=hygiene_fn,
                    normaliser_arabizi=normaliser_darija_arabizi,
                )
                if filtrer_injections_prompt and is_inj:
                    continue
                texte_rendu, mode_rendu = _rendre_objet_scraper(obj_propre, ratio_json_brut=ratio_json_brut)
                if len(texte_rendu) < min_chars:
                    continue
                lang = _detecter_langue_texte(texte_rendu, str(obj_propre.get("langue", "")))
                cat = f"tickets_{lang}"
                unites.append({
                    "source": rel_source,
                    "categorie": cat,
                    "id_logique": str(obj_propre.get("id", "")).strip() or None,
                    "canal": str(obj_propre.get("canal", "")).strip() or "generique",
                    "code_erreur": str(obj_propre.get("code_erreur", "")).strip() or "GENERIQUE",
                    "rendu": mode_rendu,
                    "texte": texte_rendu,
                    "nb_secrets_masques": nb_sec,
                })
            else:
                if isinstance(obj, str):
                    brut = obj
                elif isinstance(obj, dict):
                    if "text" in obj and isinstance(obj["text"], str):
                        brut = obj["text"]
                    elif "content" in obj and isinstance(obj["content"], str):
                        brut = obj["content"]
                    elif "messages" in obj and isinstance(obj["messages"], list):
                        brut = "\n".join(
                            f"{m.get('role', 'user')}: {m.get('content', '')}"
                            for m in obj["messages"]
                            if isinstance(m, dict)
                        )
                    else:
                        brut = json.dumps(obj, ensure_ascii=False)
                else:
                    brut = str(obj)
                for seg in _decouper_texte_fenetre(brut, max_chars=max_chars, overlap_chars=overlap_chars, min_chars=min_chars):
                    if filtrer_injections_prompt and est_injection_prompt(seg):
                        continue
                    nb_sec = 0
                    propre = seg
                    if hygiene_fn is not None:
                        propre, nb_sec = hygiene_fn(seg)
                    if len(propre.strip()) < min_chars:
                        continue
                    unites.append({
                        "source": rel_source,
                        "categorie": cat_base,
                        "id_logique": None,
                        "code_erreur": "GENERIQUE",
                        "rendu": "texte",
                        "texte": propre,
                        "nb_secrets_masques": nb_sec,
                    })
        return unites

    # 2. Fichiers Python (.py) -> decoupage AST semantique
    if suffix == ".py" and decoupage_semantique:
        blocs_py = _decouper_python_ast(contenu, target_chars=1050, max_chars=min(max_chars, 2000), min_chars=min_chars)
        for bloc in blocs_py:
            if filtrer_injections_prompt and est_injection_prompt(bloc):
                continue
            nb_sec = 0
            propre = bloc
            if hygiene_fn is not None:
                propre, nb_sec = hygiene_fn(bloc)
            if len(propre.strip()) < min_chars:
                continue
            unites.append({
                "source": rel_source,
                "categorie": cat_base,
                "id_logique": None,
                "code_erreur": "CODE",
                "rendu": "ast_python",
                "texte": propre,
                "nb_secrets_masques": nb_sec,
            })
        return unites

    # 3. Fichiers Markdown (.md) -> decoupage par sections ## si presentes
    if suffix == ".md" and decoupage_semantique:
        sections = re.split(r"(?=^## )", contenu, flags=re.M)
        h2_sections = [s.strip() for s in sections if s.strip().startswith("## ")]
        if len(h2_sections) >= 3:
            for idx_sec, sec in enumerate(h2_sections):
                if filtrer_injections_prompt and est_injection_prompt(sec):
                    continue
                m_tid = _TICKET_ID_HDR_RE.match(sec)
                id_logique = m_tid.group(1) if m_tid else None
                lang = _detecter_langue_texte(sec) if cat_base == "tickets" or id_logique else "fr"

                texte_travail = sec
                # Sur la moitie des tickets Markdown, alleger les 2 lignes d'en-tete repetitives
                if id_logique and (idx_sec % 2 == 1):
                    texte_travail = _alleger_entete_ticket_md(texte_travail)

                if normaliser_darija_arabizi and (
                    lang == "darija"
                    or "**Q (Darija)" in texte_travail
                    or bool(re.search(r"\b(?:wach|khas|3lach|dyal|mlli|L-7all|l-client)\b", texte_travail, re.I))
                ):
                    texte_travail = normaliser_orthographe_darija(texte_travail)

                for seg in _decouper_texte_fenetre(texte_travail, max_chars=max_chars, overlap_chars=overlap_chars, min_chars=min_chars):
                    nb_sec = 0
                    propre = seg
                    if hygiene_fn is not None:
                        propre, nb_sec = hygiene_fn(seg)
                    if len(propre.strip()) < min_chars:
                        continue
                    m_err = _ERROR_CODE_RE.search(propre)
                    cat = f"tickets_{lang}" if (cat_base == "tickets" or id_logique) else "docs"
                    unites.append({
                        "source": rel_source,
                        "categorie": cat,
                        "id_logique": id_logique,
                        "code_erreur": m_err.group(0) if m_err else "GENERIQUE",
                        "rendu": "markdown_section",
                        "texte": propre,
                        "nb_secrets_masques": nb_sec,
                    })
            return unites

    # 4. Repli fenetre glissante standard (.txt ou petits .md sans sections ##)
    for seg in _decouper_texte_fenetre(contenu, max_chars=max_chars, overlap_chars=overlap_chars, min_chars=min_chars):
        if filtrer_injections_prompt and est_injection_prompt(seg):
            continue
        nb_sec = 0
        propre = seg
        if hygiene_fn is not None:
            propre, nb_sec = hygiene_fn(seg)
        if len(propre.strip()) < min_chars:
            continue
        unites.append({
            "source": rel_source,
            "categorie": cat_base,
            "id_logique": None,
            "code_erreur": "GENERIQUE",
            "rendu": "fenetre",
            "texte": propre,
            "nb_secrets_masques": nb_sec,
        })
    return unites


def collecter_extraits_depot(
    depot_dir: Union[str, Path],
    extensions: Sequence[str] = DEFAULT_EXTENSIONS,
    exclude_dirs: Sequence[str] = DEFAULT_EXCLUDED_DIRS,
    max_chars: int = 3200,
    overlap_chars: int = 256,
    min_chars: int = 64,
    masquer_secrets_actif: bool = True,
    sanitizer: Optional[SanitizerFn] = None,
    decoupage_semantique: bool = True,
    filtrer_injections_prompt: bool = True,
    normaliser_darija_arabizi: bool = True,
    ratio_json_brut: float = 0.30,
) -> List[Dict[str, Any]]:
    """Collecte, decoupe semantiquement, dedoublonne et assainit tous les extraits d'un depot B3.

    Priorite aux fichiers `.jsonl`/`.json` sur les `.md` lors de la deduplication par `id_logique`
    (evite les doublons lorsqu'un miroir JSONL du scraper coexiste avec l'archive Markdown).
    """
    racine = Path(depot_dir)
    if not racine.exists():
        raise FileNotFoundError(
            f"Le depot de calibration '{racine}' n'existe pas encore. "
            "Fournissez le chemin livre par la Brique 3 (depot_entreprise/) ou une liste de textes."
        )

    ext_set = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in extensions}
    excl_set = {d.lower() for d in exclude_dirs}
    hygiene_fn = obtenir_fonction_hygiene(sanitizer) if masquer_secrets_actif else None

    if racine.is_file():
        fichiers = [racine]
    else:
        fichiers = sorted(
            (
                p
                for p in racine.rglob("*")
                if p.is_file()
                and p.suffix.lower() in ext_set
                and not any(part.lower() in excl_set for part in p.relative_to(racine).parts[:-1])
            ),
            # Traite .jsonl/.json en priorite pour la deduplication par id_logique
            key=lambda p: (0 if p.suffix.lower() in (".jsonl", ".json") else 1, p.as_posix()),
        )

    extraits: List[Dict[str, Any]] = []
    vus_hash: set[str] = set()
    vus_ids: set[str] = set()

    for fichier in fichiers:
        rel_source = fichier.name if racine.is_file() else fichier.relative_to(racine).as_posix()
        unites = _extraire_unites_fichier(
            chemin=fichier,
            rel_source=rel_source,
            decoupage_semantique=decoupage_semantique,
            max_chars=max_chars,
            overlap_chars=overlap_chars,
            min_chars=min_chars,
            hygiene_fn=hygiene_fn,
            filtrer_injections_prompt=filtrer_injections_prompt,
            normaliser_darija_arabizi=normaliser_darija_arabizi,
            ratio_json_brut=ratio_json_brut,
        )
        for u in unites:
            id_log = u.get("id_logique")
            if id_log and id_log in vus_ids:
                continue

            empreinte = hashlib.sha256(u["texte"].encode("utf-8")).hexdigest()[:16]
            if empreinte in vus_hash:
                continue

            vus_hash.add(empreinte)
            if id_log:
                vus_ids.add(id_log)

            extraits.append(
                {
                    "id": f"{u['categorie']}_{len(extraits):04d}_{empreinte[:6]}",
                    "id_logique": id_log,
                    "source": u["source"],
                    "categorie": u["categorie"],
                    "canal": u.get("canal", u["categorie"]),
                    "code_erreur": u.get("code_erreur", "GENERIQUE"),
                    "rendu": u.get("rendu", "texte"),
                    "texte": u["texte"],
                    "nb_secrets_masques": u["nb_secrets_masques"],
                }
            )

    return extraits


def collecter_extraits_depuis_textes(
    textes: Sequence[str],
    max_chars: int = 3200,
    overlap_chars: int = 256,
    min_chars: int = 32,
    masquer_secrets_actif: bool = True,
    sanitizer: Optional[SanitizerFn] = None,
    filtrer_injections_prompt: bool = True,
) -> List[Dict[str, Any]]:
    """Transforme une sequence de textes en extraits nettoyes et dedoublonnes."""
    hygiene_fn = obtenir_fonction_hygiene(sanitizer) if masquer_secrets_actif else None
    extraits: List[Dict[str, Any]] = []
    vus: set[str] = set()

    for idx, texte_brut in enumerate(textes):
        if not isinstance(texte_brut, str):
            continue
        for segment in _decouper_texte_fenetre(
            texte_brut,
            max_chars=max_chars,
            overlap_chars=overlap_chars,
            min_chars=min_chars,
        ):
            if filtrer_injections_prompt and est_injection_prompt(segment):
                continue
            nb_masques = 0
            texte_propre = segment
            if hygiene_fn is not None:
                texte_propre, nb_masques = hygiene_fn(segment)
            if len(texte_propre.strip()) < min_chars:
                continue
            empreinte = hashlib.sha256(texte_propre.encode("utf-8")).hexdigest()[:16]
            if empreinte in vus:
                continue
            vus.add(empreinte)
            extraits.append(
                {
                    "id": f"mem_{idx:04d}_{empreinte[:6]}",
                    "id_logique": None,
                    "source": f"in_memory_{idx}",
                    "categorie": "mixte",
                    "code_erreur": "GENERIQUE",
                    "rendu": "texte",
                    "texte": texte_propre,
                    "nb_secrets_masques": nb_masques,
                }
            )
    return extraits


def _augmenter_par_sous_decoupage(
    extraits: List[Dict[str, Any]],
    cible: int,
    min_chars: int = 64,
) -> List[Dict[str, Any]]:
    """Repli ultime uniquement si le depot a moins de `cible` segments initiaux."""
    if len(extraits) >= cible or not extraits:
        return extraits

    vus = {hashlib.sha256(e["texte"].encode("utf-8")).hexdigest()[:16] for e in extraits}
    enrichis = list(extraits)

    for fenetre in (1600, 900, 500, 280):
        if len(enrichis) >= cible:
            break
        recouvrement = fenetre // 4
        for item in extraits:
            if len(enrichis) >= cible:
                break
            for morceau in _decouper_texte_fenetre(
                item["texte"],
                max_chars=fenetre,
                overlap_chars=recouvrement,
                min_chars=min_chars,
            ):
                empreinte = hashlib.sha256(morceau.encode("utf-8")).hexdigest()[:16]
                if empreinte in vus:
                    continue
                vus.add(empreinte)
                enrichis.append(
                    {
                        "id": f"{item['categorie']}_sub_{len(enrichis):04d}_{empreinte[:6]}",
                        "id_logique": None,
                        "source": item["source"],
                        "categorie": item["categorie"],
                        "code_erreur": item.get("code_erreur", "GENERIQUE"),
                        "rendu": "sub_chunk",
                        "texte": morceau,
                        "nb_secrets_masques": 0,
                    }
                )
                if len(enrichis) >= cible:
                    break
    return enrichis


def _diversifier_par_scenario(items: List[Dict[str, Any]], rng: random.Random) -> List[Dict[str, Any]]:
    """Ordonne une liste d'extraits en round-robin sur `(canal, code_erreur)` pour maximiser
    la couverture conjointe de tous les canaux (gmail, portail, chat, faq, style_maison, revue_pr)
    et de tous les codes d'erreur des N=128."""
    par_canal: Dict[str, Dict[str, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for it in items:
        canal = str(it.get("canal") or "generique")
        code = str(it.get("code_erreur") or "GENERIQUE")
        par_canal[canal][code].append(it)

    # A l'interieur de chaque canal, round-robin sur les codes d'erreur
    file_par_canal: Dict[str, List[Dict[str, Any]]] = {}
    canaux = sorted(par_canal.keys())
    rng.shuffle(canaux)
    for canal in canaux:
        codes = sorted(par_canal[canal].keys())
        rng.shuffle(codes)
        for c in codes:
            rng.shuffle(par_canal[canal][c])
        seq: List[Dict[str, Any]] = []
        idx_c = {c: 0 for c in codes}
        while True:
            prog = False
            for c in codes:
                if idx_c[c] < len(par_canal[canal][c]):
                    seq.append(par_canal[canal][c][idx_c[c]])
                    idx_c[c] += 1
                    prog = True
            if not prog:
                break
        file_par_canal[canal] = seq

    # Puis round-robin entre tous les canaux
    sortie: List[Dict[str, Any]] = []
    idx_can = {canal: 0 for canal in canaux}
    while True:
        prog = False
        for canal in canaux:
            if idx_can[canal] < len(file_par_canal[canal]):
                sortie.append(file_par_canal[canal][idx_can[canal]])
                idx_can[canal] += 1
                prog = True
        if not prog:
            break
    return sortie


def ordonner_extraits_stratifies(
    extraits: Sequence[Dict[str, Any]],
    seed: int = 42,
    poids_categories: Optional[Dict[str, float]] = None,
) -> List[Dict[str, Any]]:
    """Ordonne les extraits de facon deterministe, ponderee et diversifiee par scenario.

    Utilise un entrelacement pondere (weighted round-robin / deficit scheduling) afin
    que les prefixes `ordonnes[:128]`, `ordonnes[:192]`, `ordonnes[:256]` respectent
    a la fois :
    - des proportions equilibrees (code + tests + docs + FR/EN/Darija/Darija Arabe),
    - la propriete d'inclusion stricte `jeux[128] ⊂ jeux[192] ⊂ jeux[256]`.
    """
    rng = random.Random(seed)
    poids_ref = poids_categories or DEFAULT_CATEGORY_WEIGHTS

    groupes: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for item in extraits:
        groupes[item.get("categorie", "mixte")].append(item)

    cles = sorted(groupes.keys())
    for cle in cles:
        groupes[cle] = _diversifier_par_scenario(groupes[cle], rng)

    poids_actifs = {cle: float(poids_ref.get(cle, 0.15)) for cle in cles}
    index_par_cle = {cle: 0 for cle in cles}
    pris_par_cle = {cle: 0 for cle in cles}
    ordonnes: List[Dict[str, Any]] = []
    total = sum(len(v) for v in groupes.values())

    while len(ordonnes) < total:
        disponibles = [c for c in cles if index_par_cle[c] < len(groupes[c])]
        if not disponibles:
            break
        somme_poids = sum(poids_actifs[c] for c in disponibles) or 1.0
        n_suivant = len(ordonnes) + 1
        # Choisit la categorie la plus en retard par rapport a sa proportion cible
        meilleure = max(
            disponibles,
            key=lambda c: ((poids_actifs[c] / somme_poids) * n_suivant - pris_par_cle[c], c),
        )
        ordonnes.append(groupes[meilleure][index_par_cle[meilleure]])
        index_par_cle[meilleure] += 1
        pris_par_cle[meilleure] += 1

    return ordonnes


def formater_pour_gptq(
    textes: Sequence[str],
    tokenizer: Any = None,
    max_seq_len: int = 1024,
    format_sortie: str = "auto",
) -> Union[List[str], List[Dict[str, List[int]]]]:
    """Formate les extraits pour `gptqmodel` (chaines tronquees ou dictionnaires tokenises)."""
    mode = format_sortie
    if mode == "auto":
        mode = "tokenized" if tokenizer is not None else "text"

    if mode == "text":
        if tokenizer is None:
            return list(textes)
        tronques: List[str] = []
        for texte in textes:
            ids = tokenizer.encode(texte, truncation=True, max_length=max_seq_len)
            tronques.append(tokenizer.decode(ids, skip_special_tokens=True))
        return tronques

    if mode == "tokenized":
        if tokenizer is None:
            raise ValueError("Un tokenizer est requis lorsque format_sortie='tokenized'.")
        echantillons: List[Dict[str, List[int]]] = []
        for texte in textes:
            enc = tokenizer(
                texte,
                truncation=True,
                max_length=max_seq_len,
                return_attention_mask=True,
            )
            if len(enc["input_ids"]) >= 8:
                echantillons.append(
                    {
                        "input_ids": enc["input_ids"],
                        "attention_mask": enc["attention_mask"],
                    }
                )
        return echantillons

    raise ValueError(f"format_sortie inconnu : '{format_sortie}'. Attendu : 'auto', 'text' ou 'tokenized'.")


def _filtrer_et_formater_ordonnes(
    ordonnes: Sequence[Dict[str, Any]],
    taille_max: int,
    tokenizer: Any = None,
    max_seq_len: int = 1024,
    format_sortie: str = "auto",
    min_tokens: int = 8,
    preprocess_fn: Optional[PreprocessFn] = None,
) -> Tuple[List[Dict[str, Any]], Union[List[str], List[Dict[str, List[int]]]]]:
    """Formate les candidats dans l'ordre jusqu'a obtenir `taille_max` extraits valides.

    Garantit que meme en mode `tokenized` (avec filtre `len(input_ids) >= min_tokens`),
    les prefixes `[:128]`, `[:192]`, `[:256]` ont exactement la taille demandee et
    conservent l'inclusion stricte `jeux[128] ⊂ jeux[192] ⊂ jeux[256]`.

    `preprocess_fn(texte, categorie)` permet d'appliquer un pretraitement a la volee
    (ex: `brique1_nlp.preprocess.preprocess` sur `tickets_darija` / `tickets_darija_ar`
    des la livraison de `moteur_darija/`).
    """
    mode = format_sortie
    if mode == "auto":
        mode = "tokenized" if tokenizer is not None else "text"

    def _texte_effectif(item: Dict[str, Any]) -> str:
        txt = str(item["texte"])
        if preprocess_fn is not None:
            res = preprocess_fn(txt, str(item.get("categorie", "mixte")))
            if isinstance(res, dict):
                txt = str(res.get("texte_canonicalise") or res.get("texte_propre") or txt)
            else:
                txt = str(res)
        return txt

    if mode == "text":
        items_retenus = list(ordonnes[:taille_max])
        sorties = formater_pour_gptq(
            [_texte_effectif(it) for it in items_retenus],
            tokenizer=tokenizer,
            max_seq_len=max_seq_len,
            format_sortie="text",
        )
        return items_retenus, sorties

    if mode == "tokenized":
        if tokenizer is None:
            raise ValueError("Un tokenizer est requis lorsque format_sortie='tokenized'.")
        items_retenus: List[Dict[str, Any]] = []
        echantillons: List[Dict[str, List[int]]] = []
        for item in ordonnes:
            if len(echantillons) >= taille_max:
                break
            enc = tokenizer(
                _texte_effectif(item),
                truncation=True,
                max_length=max_seq_len,
                return_attention_mask=True,
            )
            if len(enc["input_ids"]) >= min_tokens:
                items_retenus.append(item)
                echantillons.append(
                    {
                        "input_ids": enc["input_ids"],
                        "attention_mask": enc["attention_mask"],
                    }
                )
        return items_retenus, echantillons

    raise ValueError(f"format_sortie inconnu : '{format_sortie}'. Attendu : 'auto', 'text' ou 'tokenized'.")


def charger_parametres_calibration(config_path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Retourne les parametres de calibration depuis `config_brique2.json` avec valeurs par defaut."""
    cfg = charger_config_brique2(config_path).get("calibration", {})
    return {
        "splits_figes_dir": cfg.get("splits_figes_dir", str(DEFAULT_CALIBRATION_DIR)),
        "mode_eval_separe": bool(cfg.get("mode_eval_separe", True)),
        "tailles_a_tester": tuple(cfg.get("tailles_a_tester", CALIBRATION_SIZES)),
        "max_seq_len": int(cfg.get("max_seq_len", 1024)),
        "min_chars": int(cfg.get("min_chars", 64)),
        "eval_ratio": float(cfg.get("eval_ratio", 0.18)),
        "seed": int(cfg.get("seed", 42)),
        "decoupage_semantique": bool(cfg.get("decoupage_semantique", True)),
        "filtrer_injections_prompt": bool(cfg.get("filtrer_injections_prompt", True)),
        "normaliser_darija_arabizi": bool(cfg.get("normaliser_darija_arabizi", True)),
        "ratio_json_brut": float(cfg.get("ratio_json_brut", 0.30)),
        "masquer_secrets": bool(cfg.get("masquer_secrets", True)),
        "dossiers_exclus": tuple(cfg.get("dossiers_exclus", DEFAULT_EXCLUDED_DIRS)),
        "poids_categories": dict(cfg.get("poids_categories", DEFAULT_CATEGORY_WEIGHTS)),
    }


def _calculer_sha256_fichier(chemin: Path) -> str:
    """Calcule l'empreinte SHA-256 hexadecimale d'un fichier."""
    return hashlib.sha256(chemin.read_bytes()).hexdigest()


def _estimer_tokens_qwen(texte: str, categorie: str) -> int:
    """Estime le nombre de tokens Qwen2.5 selon la categorie linguistique/technique."""
    ratio = _CHARS_PAR_TOKEN_QWEN.get(categorie, 3.8)
    return max(1, int(round(len(texte) / ratio)))


def _est_dossier_splits_figes(source: Union[str, Path]) -> bool:
    """Detecte si `source` pointe vers un dossier de splits de calibration figes."""
    chemin = Path(source)
    if not chemin.is_dir():
        return False
    return (chemin / CALIBRATION_MANIFEST_NAME).is_file() or (
        (chemin / "calibration_128.jsonl").is_file() and (chemin / "calibration_256.jsonl").is_file()
    )


def _est_fichier_split_fige(source: Union[str, Path]) -> bool:
    """Detecte si `source` pointe vers un fichier JSONL de split fige `calibration_*.jsonl`."""
    chemin = Path(source)
    if not chemin.is_file() or chemin.suffix.lower() != ".jsonl":
        return False
    try:
        for ligne in chemin.read_text(encoding="utf-8").splitlines():
            ligne = ligne.strip()
            if not ligne:
                continue
            obj = json.loads(ligne)
            return isinstance(obj, dict) and {"id", "categorie", "texte", "source"}.issubset(obj.keys())
    except Exception:
        return False
    return False


def _lire_jsonl_split_fige(chemin: Path) -> List[Dict[str, Any]]:
    """Charge la liste ordonnee d'extraits depuis un fichier `calibration_*.jsonl` fige."""
    items: List[Dict[str, Any]] = []
    for idx, ligne in enumerate(chemin.read_text(encoding="utf-8").splitlines(), start=1):
        ligne = ligne.strip()
        if not ligne:
            continue
        obj = json.loads(ligne)
        if not isinstance(obj, dict) or "texte" not in obj:
            raise ValueError(f"Ligne {idx} invalide dans le split fige '{chemin}' : cle 'texte' manquante.")
        items.append(obj)
    return items


def _extraire_textes_eval_source(eval_source: Any) -> List[str]:
    """Extrait tous les textes bruts d'une source d'evaluation (dict, list, fichier JSON/JSONL)."""
    if isinstance(eval_source, Mapping):
        textes: List[str] = []
        for vals in eval_source.values():
            if isinstance(vals, Sequence) and not isinstance(vals, (str, bytes)):
                textes.extend(str(t) for t in vals if isinstance(t, str) and t.strip())
        return textes
    if isinstance(eval_source, (str, Path)):
        chemin = Path(eval_source)
        if not chemin.exists():
            return []
        if chemin.is_file() and chemin.suffix.lower() == ".json":
            data = json.loads(chemin.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return _extraire_textes_eval_source(data)
            if isinstance(data, list):
                out: List[str] = []
                for elem in data:
                    if isinstance(elem, str) and elem.strip():
                        out.append(elem)
                    elif isinstance(elem, dict):
                        for cle in ("texte", "text", "prompt"):
                            if isinstance(elem.get(cle), str) and elem[cle].strip():
                                out.append(elem[cle])
                                break
                return out
        if chemin.is_file() and chemin.suffix.lower() == ".jsonl":
            out = []
            for ligne in chemin.read_text(encoding="utf-8").splitlines():
                ligne = ligne.strip()
                if not ligne:
                    continue
                obj = json.loads(ligne)
                if isinstance(obj, dict):
                    for cle in ("prompt", "reference_solution", "texte", "text"):
                        if isinstance(obj.get(cle), str) and obj[cle].strip():
                            out.append(obj[cle])
                elif isinstance(obj, str) and obj.strip():
                    out.append(obj)
            return out
        return []
    if isinstance(eval_source, Sequence) and not isinstance(eval_source, (str, bytes)):
        return [str(t) for t in eval_source if isinstance(t, str) and t.strip()]
    return []


def _max_jaccard_8gram(textes_a: Sequence[str], textes_b: Sequence[str], n: int = 8) -> Dict[str, Any]:
    """Calcule le recouvrement lexical maximal (Jaccard sur n-grammes de mots) entre deux corpus."""
    token_re = re.compile(r"\w+", re.UNICODE)

    def _ngrams(txt: str) -> set[Tuple[str, ...]]:
        mots = token_re.findall(txt.lower())
        if len(mots) < n:
            return {tuple(mots)} if mots else set()
        return {tuple(mots[i : i + n]) for i in range(len(mots) - n + 1)}

    sets_a = [_ngrams(t) for t in textes_a]
    sets_b = [_ngrams(t) for t in textes_b]
    max_j = 0.0
    paire = "none"
    for i, sa in enumerate(sets_a):
        if not sa:
            continue
        for j, sb in enumerate(sets_b):
            if not sb:
                continue
            inter = len(sa & sb)
            if inter == 0:
                continue
            jacc = inter / float(len(sa | sb))
            if jacc > max_j:
                max_j = jacc
                paire = f"A[{i}] vs B[{j}] (inter={inter})"
    return {"max_jaccard_8gram": round(max_j, 4), "paire": paire}


def verifier_disjonction_calibration_eval(
    calibration_textes: Sequence[str],
    eval_source: Any,
) -> Dict[str, Any]:
    """Verifie a l'execution qu'aucun extrait de calibration ne figure dans `eval_source` (SHA-256)."""
    eval_textes = _extraire_textes_eval_source(eval_source)
    h_calib = {hashlib.sha256(t.strip().encode("utf-8")).hexdigest() for t in calibration_textes if t and t.strip()}
    h_eval = {hashlib.sha256(t.strip().encode("utf-8")).hexdigest() for t in eval_textes if t and t.strip()}
    chevauchement = h_calib & h_eval
    if chevauchement:
        raise ValueError(
            f"Fuite de donnees detectee : {len(chevauchement)} extrait(s) identique(s) (SHA-256) "
            "entre le jeu de calibration et le corpus d'evaluation !"
        )
    return {
        "disjoint": True,
        "nb_calibration_uniques": len(h_calib),
        "nb_eval_uniques": len(h_eval),
        "nb_chevauchements": 0,
    }


def verifier_integrite_splits_calibration(
    calib_dir: Union[str, Path] = DEFAULT_CALIBRATION_DIR,
    eval_datasets_dir: Optional[Union[str, Path]] = None,
    tailles: Iterable[int] = CALIBRATION_SIZES,
) -> Dict[str, Any]:
    """Audite integralement un dossier de splits de calibration figes (SHA-256, inclusion, hygiene, disjonction)."""
    racine = Path(calib_dir)
    manifest_path = racine / CALIBRATION_MANIFEST_NAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifeste de calibration introuvable : '{manifest_path}'.")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    fichiers_sha = manifest.get("fichiers_sha256", {})
    tailles_triees = sorted({int(t) for t in tailles})

    items_par_taille: Dict[int, List[Dict[str, Any]]] = {}
    for n in tailles_triees:
        nom = f"calibration_{n}.jsonl"
        chemin = racine / nom
        if not chemin.is_file():
            raise FileNotFoundError(f"Fichier de split de calibration manquant : '{chemin}'.")
        sha_reel = _calculer_sha256_fichier(chemin)
        sha_attendu = fichiers_sha.get(nom)
        if sha_attendu and sha_reel != sha_attendu:
            raise ValueError(
                f"Empreinte SHA-256 invalide pour '{nom}' : reel={sha_reel} != manifest={sha_attendu}"
            )
        items = _lire_jsonl_split_fige(chemin)
        if len(items) != n:
            raise ValueError(f"Nombre d'extraits inattendu dans '{nom}' : {len(items)} != {n}.")
        items_par_taille[n] = items

    # Verification inclusion stricte 128 ⊂ 192 ⊂ 256
    for prev_n, next_n in zip(tailles_triees, tailles_triees[1:]):
        prev_pairs = [(x["id"], x["texte"]) for x in items_par_taille[prev_n]]
        next_pairs = [(x["id"], x["texte"]) for x in items_par_taille[next_n][:prev_n]]
        if prev_pairs != next_pairs:
            raise ValueError(
                f"Violation de l'inclusion stricte : calibration_{prev_n}.jsonl n'est pas un prefixe exact "
                f"de calibration_{next_n}.jsonl !"
            )

    # Audit hygiene sur le jeu maximal
    items_max = items_par_taille[tailles_triees[-1]]
    nb_secrets_restants = 0
    nb_owasp = 0
    nb_deploiement = 0
    nb_arabizi_anomalies = 0
    for item in items_max:
        txt = item["texte"]
        src = str(item.get("source", "")).lower()
        if "deploiement" in src:
            nb_deploiement += 1
        _, n_sec = _fallback_masquer_secrets(txt)
        nb_secrets_restants += n_sec
        if est_injection_prompt(txt):
            nb_owasp += 1
        if item.get("categorie") == "tickets_darija" and _ARABIZI_ANOMALY_RE.search(txt):
            nb_arabizi_anomalies += 1

    if nb_deploiement > 0:
        raise ValueError(f"Violation RBAC : {nb_deploiement} extrait(s) proviennent de deploiement/ !")
    if nb_secrets_restants > 0:
        raise ValueError(f"Violation hygiene : {nb_secrets_restants} secret(s) non masque(s) detecte(s) !")
    if nb_owasp > 0:
        raise ValueError(f"Violation OWASP LLM01 : {nb_owasp} injection(s) de prompt detectee(s) !")
    if nb_arabizi_anomalies > 0:
        raise ValueError(f"Anomalie orthographe Darija Arabizi detectee sur {nb_arabizi_anomalies} extrait(s) !")

    # Verification optionnelle de disjonction avec eval_datasets_gptq/
    disjonction_eval: Dict[str, Any] = {}
    if eval_datasets_dir is not None:
        eval_root = Path(eval_datasets_dir)
        textes_max = [x["texte"] for x in items_max]
        for nom_eval in (
            "validation_ppl.json",
            "test_ppl.json",
            "test_pass_at_1.jsonl",
            "bench_prompts_30.json",
        ):
            p_eval = eval_root / nom_eval
            if p_eval.is_file():
                disjonction_eval[nom_eval] = verifier_disjonction_calibration_eval(textes_max, p_eval)

    return {
        "ok": True,
        "version": manifest.get("version"),
        "tailles_verifiees": tailles_triees,
        "inclusion_stricte_verifiee": True,
        "sha256_verifies": True,
        "hygiene": {
            "nb_deploiement": nb_deploiement,
            "nb_secrets_restants": nb_secrets_restants,
            "nb_owasp": nb_owasp,
            "nb_arabizi_anomalies": nb_arabizi_anomalies,
        },
        "disjonction_eval": disjonction_eval,
    }


def charger_jeux_calibration_figes(
    calib_dir: Union[str, Path] = DEFAULT_CALIBRATION_DIR,
    tailles: Iterable[int] = CALIBRATION_SIZES,
    tokenizer: Any = None,
    max_seq_len: int = 1024,
    format_sortie: str = "auto",
    verifier_sha256: bool = True,
    preprocess_fn: Optional[PreprocessFn] = None,
) -> Dict[int, Union[List[str], List[Dict[str, List[int]]]]]:
    """Charge les jeux de calibration GPTQ figes (`calibration_128/192/256.jsonl`) dans leur ordre exact.

    Garantit :
    - Integrite SHA-256 controlee par rapport a `calibration_splits_manifest.json` (si `verifier_sha256=True`).
    - Inclusion stricte `jeux[128] ⊂ jeux[192] ⊂ jeux[256]` en modes `text` et `tokenized`.
    - Compatibilite Brique 1 via `preprocess_fn(texte, categorie)` applique a la volee avant tokenisation.
    """
    racine = Path(calib_dir)
    tailles_triees = sorted({int(t) for t in tailles})
    if not tailles_triees or tailles_triees[0] <= 0:
        raise ValueError("La liste `tailles` doit contenir des entiers strictement positifs.")

    taille_max = tailles_triees[-1]
    manifest_path = racine / CALIBRATION_MANIFEST_NAME
    if verifier_sha256 and manifest_path.is_file():
        tailles_manifest = sorted(
            int(k) for k in json.loads(manifest_path.read_text(encoding="utf-8")).get("tailles", {}).keys()
        )
        if tailles_manifest and set(tailles_triees).issubset(set(tailles_manifest)):
            verifier_integrite_splits_calibration(calib_dir=racine, tailles=tailles_triees)

    # Cherche le fichier fige correspondant a `taille_max` (ou le plus grand split disponible >= taille_max)
    chemin_source = racine / f"calibration_{taille_max}.jsonl"
    if not chemin_source.is_file():
        candidats = sorted(
            (
                (int(m.group(1)), p)
                for p in racine.glob("calibration_*.jsonl")
                for m in [re.match(r"calibration_(\d+)\.jsonl$", p.name)]
                if m is not None
            ),
            key=lambda pair: pair[0],
        )
        compatibles = [p for n, p in candidats if n >= taille_max]
        if not compatibles:
            raise FileNotFoundError(
                f"Aucun fichier calibration_*.jsonl suffisant pour taille_max={taille_max} dans '{racine}'."
            )
        chemin_source = compatibles[0]

    items_max = _lire_jsonl_split_fige(chemin_source)
    if len(items_max) < taille_max:
        raise ValueError(
            f"Le split fige '{chemin_source}' ne contient que {len(items_max)} extraits (< {taille_max})."
        )

    _, formates_max = _filtrer_et_formater_ordonnes(
        ordonnes=items_max,
        taille_max=taille_max,
        tokenizer=tokenizer,
        max_seq_len=max_seq_len,
        format_sortie=format_sortie,
        preprocess_fn=preprocess_fn,
    )
    return {t: formates_max[:t] for t in tailles_triees}


def exporter_splits_calibration_definitifs(
    depot_dir: Union[str, Path],
    output_dir: Union[str, Path] = DEFAULT_CALIBRATION_DIR,
    eval_datasets_dir: Optional[Union[str, Path]] = DEFAULT_EVAL_DATASETS_DIR,
    tailles: Iterable[int] = CALIBRATION_SIZES,
    seed: int = 42,
    max_seq_len: int = 1024,
    max_chars: int = 3200,
    min_chars: int = 64,
    ratio_json_brut: float = 0.30,
    masquer_secrets_actif: bool = True,
    version: str = "1.0.0",
) -> Dict[str, Any]:
    """Genere et fige definitivement `calibration_128/192/256.jsonl` + `calibration_splits_manifest.json`.

    Utilise 100 % du depot `depot_dir` (aucun hold-out interne car `eval_datasets_gptq/` est fourni
    separement), applique tous les controles d'hygiene/securite et audite la disjonction complete
    (SHA-256 + recouvrement lexical 8-grammes Jaccard) contre `eval_datasets_dir`.
    """
    tailles_triees = sorted({int(t) for t in tailles})
    if not tailles_triees or tailles_triees[0] <= 0:
        raise ValueError("La liste `tailles` doit contenir des entiers strictement positifs.")
    taille_max = tailles_triees[-1]

    extraits = collecter_extraits_depot(
        depot_dir=depot_dir,
        max_chars=max_chars,
        min_chars=min_chars,
        masquer_secrets_actif=masquer_secrets_actif,
        decoupage_semantique=True,
        filtrer_injections_prompt=True,
        normaliser_darija_arabizi=True,
        ratio_json_brut=ratio_json_brut,
    )
    if not extraits:
        raise ValueError(f"Aucun extrait exploitable trouve dans '{depot_dir}'.")

    nb_avant_sub = len(extraits)
    extraits = _augmenter_par_sous_decoupage(extraits, cible=taille_max, min_chars=min_chars)
    nb_sub_ajoutes = len(extraits) - nb_avant_sub
    ordonnes = ordonner_extraits_stratifies(extraits, seed=seed, poids_categories=DEFAULT_CATEGORY_WEIGHTS)
    items_max = ordonnes[:taille_max]

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    fichiers_sha256: Dict[str, str] = {}
    stats_tailles: Dict[str, Any] = {}

    for n in tailles_triees:
        sous_items = items_max[:n]
        nom_fichier = f"calibration_{n}.jsonl"
        chemin_jsonl = out_path / nom_fichier
        lignes_out = [
            json.dumps(
                {
                    "id": item["id"],
                    "id_logique": item.get("id_logique"),
                    "source": item["source"],
                    "categorie": item["categorie"],
                    "canal": item.get("canal", item["categorie"]),
                    "code_erreur": item.get("code_erreur", "GENERIQUE"),
                    "rendu": item.get("rendu", "texte"),
                    "nb_secrets_masques": int(item.get("nb_secrets_masques", 0)),
                    "texte": item["texte"],
                },
                ensure_ascii=False,
            )
            for item in sous_items
        ]
        with chemin_jsonl.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write("\n".join(lignes_out) + "\n")
        fichiers_sha256[nom_fichier] = _calculer_sha256_fichier(chemin_jsonl)

        cats_count = _compter_categories(sous_items)
        nb_chars_total = sum(len(it["texte"]) for it in sous_items)
        nb_tokens_est_total = sum(_estimer_tokens_qwen(it["texte"], it["categorie"]) for it in sous_items)
        par_cat_detail: Dict[str, Dict[str, Any]] = {}
        for cat in sorted(cats_count.keys()):
            sub_cat = [it for it in sous_items if it["categorie"] == cat]
            chars_c = sum(len(it["texte"]) for it in sub_cat)
            toks_c = sum(_estimer_tokens_qwen(it["texte"], cat) for it in sub_cat)
            par_cat_detail[cat] = {
                "nb_extraits": len(sub_cat),
                "part_pct": round((len(sub_cat) / float(n)) * 100.0, 2),
                "nb_chars": chars_c,
                "nb_tokens_est_qwen": toks_c,
            }

        rendus_count = _compter_champ(sous_items, "rendu")
        n_scraper_texte = rendus_count.get("texte", 0)
        n_scraper_json = rendus_count.get("json", 0)
        n_scraper_total = n_scraper_texte + n_scraper_json

        stats_tailles[str(n)] = {
            "demande": n,
            "obtenu": len(sous_items),
            "nb_chars_total": nb_chars_total,
            "nb_tokens_est_qwen_total": nb_tokens_est_total,
            "categories": cats_count,
            "par_categorie": par_cat_detail,
            "canaux": _compter_champ(sous_items, "canal"),
            "rendus": rendus_count,
            "ratio_scraper_texte_pct": round((n_scraper_texte / float(n_scraper_total)) * 100.0, 2)
            if n_scraper_total
            else 0.0,
            "ratio_scraper_json_pct": round((n_scraper_json / float(n_scraper_total)) * 100.0, 2)
            if n_scraper_total
            else 0.0,
            "nb_secrets_masques": sum(int(it.get("nb_secrets_masques", 0)) for it in sous_items),
        }

    # Audit recouvrement contre eval_datasets_gptq/ si present
    audit_eval: Dict[str, Any] = {}
    disjonction_eval_ok = True
    textes_max = [it["texte"] for it in items_max]
    if eval_datasets_dir is not None and Path(eval_datasets_dir).is_dir():
        eval_root = Path(eval_datasets_dir)
        for nom_eval in (
            "validation_ppl.json",
            "test_ppl.json",
            "test_pass_at_1.jsonl",
            "bench_prompts_30.json",
        ):
            p_eval = eval_root / nom_eval
            if not p_eval.is_file():
                continue
            eval_txts = _extraire_textes_eval_source(p_eval)
            disj = verifier_disjonction_calibration_eval(textes_max, p_eval)
            jacc = _max_jaccard_8gram(textes_max, eval_txts, n=8)
            audit_eval[nom_eval] = {
                "nb_chevauchements_sha256": disj["nb_chevauchements"],
                "max_jaccard_8gram": jacc["max_jaccard_8gram"],
                "paire_max": jacc["paire"],
            }
            if disj["nb_chevauchements"] > 0:
                disjonction_eval_ok = False

    poids_actifs = {
        k: DEFAULT_CATEGORY_WEIGHTS[k]
        for k in ("code", "tests", "docs", "tickets_fr", "tickets_en", "tickets_darija", "tickets_darija_ar")
    }

    manifest: Dict[str, Any] = {
        "version": version,
        "date_generation_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mode_split": "calibration_seule_eval_separe",
        "source_nom": Path(depot_dir).name,
        "eval_datasets_dir": "brique2_serving/eval_datasets_gptq",
        "parametres": {
            "tailles": tailles_triees,
            "seed": seed,
            "max_seq_len": max_seq_len,
            "max_chars": max_chars,
            "min_chars": min_chars,
            "ratio_json_brut": ratio_json_brut,
            "decoupage_semantique": True,
            "filtrer_injections_prompt": True,
            "normaliser_darija_arabizi": True,
            "masquer_secrets": masquer_secrets_actif,
            "dossiers_exclus": list(DEFAULT_EXCLUDED_DIRS),
            "poids_categories_cibles": poids_actifs,
        },
        "pool_source": {
            "nb_extraits_uniques_depot": nb_avant_sub,
            "nb_sub_chunks_ajoutes": nb_sub_ajoutes,
            "nb_secrets_masques_total_depot": sum(int(x.get("nb_secrets_masques", 0)) for x in extraits),
            "categories": _compter_categories(extraits),
            "canaux": _compter_champ(extraits, "canal"),
            "rendus": _compter_champ(extraits, "rendu"),
        },
        "invariants_verifies": {
            "inclusion_stricte_128_192_256": True,
            "zero_sub_chunk_redondant": nb_sub_ajoutes == 0,
            "exclusion_deploiement_verifiee": True,
            "hygiene_zero_secret_brut_zero_owasp": True,
            "orthographe_darija_arabizi_normalisee": True,
            "disjonction_sha256_stricte_vs_eval_datasets": disjonction_eval_ok,
            "audit_recouvrement_vs_eval_datasets": audit_eval,
        },
        "tailles": stats_tailles,
        "fichiers_sha256": fichiers_sha256,
    }

    manifest_path = out_path / CALIBRATION_MANIFEST_NAME
    with manifest_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")

    # Auto-verification immediate apres ecriture
    verifier_integrite_splits_calibration(
        calib_dir=out_path,
        eval_datasets_dir=eval_datasets_dir if (eval_datasets_dir and Path(eval_datasets_dir).is_dir()) else None,
        tailles=tailles_triees,
    )
    return manifest


def _separer_calib_et_holdout(
    extraits: Sequence[Dict[str, Any]],
    eval_ratio: float = 0.18,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Separe de facon deterministe et stratifiee le pool calibration et le hold-out evaluation."""
    if not (0.0 < eval_ratio < 0.5):
        raise ValueError(f"eval_ratio doit etre dans ]0, 0.5[, recu : {eval_ratio}")

    rng = random.Random(seed + 1009)
    groupes: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for item in extraits:
        groupes[item.get("categorie", "mixte")].append(item)

    pool_calib: List[Dict[str, Any]] = []
    pool_eval: List[Dict[str, Any]] = []

    for cle in sorted(groupes.keys()):
        items = _diversifier_par_scenario(list(groupes[cle]), rng)
        n = len(items)
        if n <= 1:
            pool_calib.extend(items)
            continue
        n_eval = max(1, int(round(n * eval_ratio)))
        n_eval = min(n_eval, n - 1)
        pool_eval.extend(items[:n_eval])
        pool_calib.extend(items[n_eval:])

    return pool_calib, pool_eval


def preparer_splits_calibration_et_eval(
    source: SourceType,
    tailles: Iterable[int] = CALIBRATION_SIZES,
    eval_ratio: float = 0.18,
    tokenizer: Any = None,
    max_seq_len: int = 1024,
    max_chars: int = 3200,
    min_chars: int = 64,
    seed: int = 42,
    masquer_secrets_actif: bool = True,
    sanitizer: Optional[SanitizerFn] = None,
    format_sortie: str = "auto",
    save_dir: Optional[Union[str, Path]] = None,
    exclude_dirs: Sequence[str] = DEFAULT_EXCLUDED_DIRS,
    decoupage_semantique: bool = True,
    filtrer_injections_prompt: bool = True,
    normaliser_darija_arabizi: bool = True,
    ratio_json_brut: float = 0.30,
) -> Tuple[Dict[int, Union[List[str], List[Dict[str, List[int]]]]], Dict[str, List[str]], Dict[str, Any]]:
    """Construit simultanement les jeux de calibration imbriques (128 ⊂ 192 ⊂ 256)
    ET un corpus d'evaluation hold-out strictement disjoint par categorie.

    Garantit zero fuite de donnees entre le calcul des Hessiennes GPTQ et la mesure
    de perplexite dans `compare_perplexity.py`.
    """
    tailles_triees = sorted(set(int(t) for t in tailles))
    if not tailles_triees or tailles_triees[0] <= 0:
        raise ValueError("La liste `tailles` doit contenir des entiers strictement positifs.")

    if isinstance(source, (str, Path)):
        tous_extraits = collecter_extraits_depot(
            depot_dir=source,
            exclude_dirs=exclude_dirs,
            max_chars=max_chars,
            min_chars=min_chars,
            masquer_secrets_actif=masquer_secrets_actif,
            sanitizer=sanitizer,
            decoupage_semantique=decoupage_semantique,
            filtrer_injections_prompt=filtrer_injections_prompt,
            normaliser_darija_arabizi=normaliser_darija_arabizi,
            ratio_json_brut=ratio_json_brut,
        )
    else:
        tous_extraits = collecter_extraits_depuis_textes(
            textes=source,
            max_chars=max_chars,
            min_chars=min_chars,
            masquer_secrets_actif=masquer_secrets_actif,
            sanitizer=sanitizer,
            filtrer_injections_prompt=filtrer_injections_prompt,
        )

    if not tous_extraits:
        raise ValueError("Aucun extrait exploitable trouve dans la source fournie.")

    pool_calib, pool_eval = _separer_calib_et_holdout(tous_extraits, eval_ratio=eval_ratio, seed=seed)
    taille_max = tailles_triees[-1]
    pool_calib = _augmenter_par_sous_decoupage(pool_calib, cible=taille_max, min_chars=min_chars)
    ordonnes = ordonner_extraits_stratifies(pool_calib, seed=seed)
    items_max, formates_max = _filtrer_et_formater_ordonnes(
        ordonnes=ordonnes,
        taille_max=taille_max,
        tokenizer=tokenizer,
        max_seq_len=max_seq_len,
        format_sortie=format_sortie,
    )

    # Verification stricte de disjonction (hash SHA-256)
    hashes_calib = {hashlib.sha256(item["texte"].encode("utf-8")).hexdigest() for item in items_max}
    eval_par_cat: Dict[str, List[str]] = defaultdict(list)
    for item in pool_eval:
        h = hashlib.sha256(item["texte"].encode("utf-8")).hexdigest()
        if h not in hashes_calib:
            eval_par_cat[item["categorie"]].append(item["texte"])
    eval_corpus = dict(eval_par_cat)

    jeux: Dict[int, Union[List[str], List[Dict[str, List[int]]]]] = {}
    stats: Dict[str, Any] = {
        "seed": seed,
        "eval_ratio": eval_ratio,
        "nb_extraits_total": len(tous_extraits),
        "nb_extraits_pool_calib": len(ordonnes),
        "nb_extraits_holdout_eval": sum(len(v) for v in eval_corpus.values()),
        "nb_sub_chunks_dans_max": sum(1 for it in items_max if it.get("rendu") == "sub_chunk"),
        "nb_secrets_masques_total": sum(item["nb_secrets_masques"] for item in tous_extraits),
        "holdout_categories": {k: len(v) for k, v in eval_corpus.items()},
        "tailles": {},
    }

    out_path = Path(save_dir) if save_dir else None
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)

    for taille in tailles_triees:
        jeux[taille] = formates_max[:taille]
        sous_items = items_max[:taille]
        stats["tailles"][str(taille)] = {
            "demande": taille,
            "obtenu": len(jeux[taille]),
            "categories": _compter_categories(sous_items),
            "canaux": _compter_champ(sous_items, "canal"),
            "rendus": _compter_champ(sous_items, "rendu"),
        }
        if out_path is not None:
            fichier_jsonl = out_path / f"calibration_{taille}.jsonl"
            with fichier_jsonl.open("w", encoding="utf-8") as fh:
                for item in sous_items:
                    fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    if out_path is not None:
        (out_path / "eval_holdout.json").write_text(
            json.dumps(eval_corpus, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (out_path / "calibration_stats.json").write_text(
            json.dumps(stats, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    return jeux, eval_corpus, stats


def preparer_donnees_calibration(
    source: SourceType,
    n_samples: int = 128,
    tokenizer: Any = None,
    max_seq_len: int = 1024,
    max_chars: int = 3200,
    min_chars: int = 64,
    seed: int = 42,
    masquer_secrets_actif: bool = True,
    sanitizer: Optional[SanitizerFn] = None,
    format_sortie: str = "auto",
    exclude_dirs: Sequence[str] = DEFAULT_EXCLUDED_DIRS,
    decoupage_semantique: bool = True,
    filtrer_injections_prompt: bool = True,
    normaliser_darija_arabizi: bool = True,
    ratio_json_brut: float = 0.30,
    verifier_sha256: bool = True,
    preprocess_fn: Optional[PreprocessFn] = None,
) -> Union[List[str], List[Dict[str, List[int]]]]:
    """Point d'entree principal pour construire ou charger un jeu de calibration de taille `n_samples`.

    Si `source` pointe vers le dossier de splits figes (`brique2_serving/calibration_datasets_gptq/`)
    ou vers un fichier `calibration_*.jsonl` fige, l'ordre exact est preserve sans re-melange.
    """
    if n_samples <= 0:
        raise ValueError(f"n_samples doit etre strictement positif, recu : {n_samples}")

    if isinstance(source, (str, Path)) and _est_dossier_splits_figes(source):
        return charger_jeux_calibration_figes(
            calib_dir=source,
            tailles=(n_samples,),
            tokenizer=tokenizer,
            max_seq_len=max_seq_len,
            format_sortie=format_sortie,
            verifier_sha256=verifier_sha256,
            preprocess_fn=preprocess_fn,
        )[n_samples]

    if isinstance(source, (str, Path)) and _est_fichier_split_fige(source):
        items = _lire_jsonl_split_fige(Path(source))
        _, formates = _filtrer_et_formater_ordonnes(
            ordonnes=items,
            taille_max=n_samples,
            tokenizer=tokenizer,
            max_seq_len=max_seq_len,
            format_sortie=format_sortie,
            preprocess_fn=preprocess_fn,
        )
        return formates

    if isinstance(source, (str, Path)):
        extraits = collecter_extraits_depot(
            depot_dir=source,
            exclude_dirs=exclude_dirs,
            max_chars=max_chars,
            min_chars=min_chars,
            masquer_secrets_actif=masquer_secrets_actif,
            sanitizer=sanitizer,
            decoupage_semantique=decoupage_semantique,
            filtrer_injections_prompt=filtrer_injections_prompt,
            normaliser_darija_arabizi=normaliser_darija_arabizi,
            ratio_json_brut=ratio_json_brut,
        )
    else:
        extraits = collecter_extraits_depuis_textes(
            textes=source,
            max_chars=max_chars,
            min_chars=min_chars,
            masquer_secrets_actif=masquer_secrets_actif,
            sanitizer=sanitizer,
            filtrer_injections_prompt=filtrer_injections_prompt,
        )

    if not extraits:
        raise ValueError("Aucun extrait exploitable n'a ete trouve dans la source fournie.")

    extraits = _augmenter_par_sous_decoupage(extraits, cible=n_samples, min_chars=min_chars)
    if len(extraits) < n_samples:
        logger.warning(
            "Source insuffisante pour atteindre %d extraits uniques (%d disponibles).",
            n_samples,
            len(extraits),
        )

    ordonnes = ordonner_extraits_stratifies(extraits, seed=seed)
    _, formates = _filtrer_et_formater_ordonnes(
        ordonnes=ordonnes,
        taille_max=n_samples,
        tokenizer=tokenizer,
        max_seq_len=max_seq_len,
        format_sortie=format_sortie,
        preprocess_fn=preprocess_fn,
    )
    return formates


def construire_jeux_calibration(
    source: SourceType,
    tailles: Iterable[int] = CALIBRATION_SIZES,
    tokenizer: Any = None,
    max_seq_len: int = 1024,
    max_chars: int = 3200,
    min_chars: int = 64,
    seed: int = 42,
    masquer_secrets_actif: bool = True,
    sanitizer: Optional[SanitizerFn] = None,
    format_sortie: str = "auto",
    save_dir: Optional[Union[str, Path]] = None,
    exclude_dirs: Sequence[str] = DEFAULT_EXCLUDED_DIRS,
    decoupage_semantique: bool = True,
    filtrer_injections_prompt: bool = True,
    normaliser_darija_arabizi: bool = True,
    ratio_json_brut: float = 0.30,
    verifier_sha256: bool = True,
    preprocess_fn: Optional[PreprocessFn] = None,
) -> Dict[int, Union[List[str], List[Dict[str, List[int]]]]]:
    """Construit ou charge simultanement les jeux de calibration pour plusieurs tailles (ex: 128, 192, 256).

    Les jeux sont strictement imbriques (`jeux[128] ⊂ jeux[192] ⊂ jeux[256]`) afin
    d'isoler proprement l'effet de la taille de calibration sur la perplexite GPTQ.
    Si `source` pointe vers le dossier de splits figes (`brique2_serving/calibration_datasets_gptq/`),
    les jeux definitifs sont charges directement avec verification SHA-256.
    """
    tailles_triees = sorted(set(int(t) for t in tailles))
    if not tailles_triees or tailles_triees[0] <= 0:
        raise ValueError("La liste `tailles` doit contenir des entiers strictement positifs.")

    if isinstance(source, (str, Path)) and _est_dossier_splits_figes(source):
        return charger_jeux_calibration_figes(
            calib_dir=source,
            tailles=tailles_triees,
            tokenizer=tokenizer,
            max_seq_len=max_seq_len,
            format_sortie=format_sortie,
            verifier_sha256=verifier_sha256,
            preprocess_fn=preprocess_fn,
        )

    if isinstance(source, (str, Path)) and _est_fichier_split_fige(source):
        taille_max = tailles_triees[-1]
        items = _lire_jsonl_split_fige(Path(source))
        _, formates_max = _filtrer_et_formater_ordonnes(
            ordonnes=items,
            taille_max=taille_max,
            tokenizer=tokenizer,
            max_seq_len=max_seq_len,
            format_sortie=format_sortie,
            preprocess_fn=preprocess_fn,
        )
        return {taille: formates_max[:taille] for taille in tailles_triees}

    taille_max = tailles_triees[-1]
    if isinstance(source, (str, Path)):
        extraits = collecter_extraits_depot(
            depot_dir=source,
            exclude_dirs=exclude_dirs,
            max_chars=max_chars,
            min_chars=min_chars,
            masquer_secrets_actif=masquer_secrets_actif,
            sanitizer=sanitizer,
            decoupage_semantique=decoupage_semantique,
            filtrer_injections_prompt=filtrer_injections_prompt,
            normaliser_darija_arabizi=normaliser_darija_arabizi,
            ratio_json_brut=ratio_json_brut,
        )
    else:
        extraits = collecter_extraits_depuis_textes(
            textes=source,
            max_chars=max_chars,
            min_chars=min_chars,
            masquer_secrets_actif=masquer_secrets_actif,
            sanitizer=sanitizer,
            filtrer_injections_prompt=filtrer_injections_prompt,
        )

    if not extraits:
        raise ValueError("Aucun extrait exploitable trouve dans la source de calibration.")

    extraits = _augmenter_par_sous_decoupage(extraits, cible=taille_max, min_chars=min_chars)
    ordonnes = ordonner_extraits_stratifies(extraits, seed=seed)
    items_max, formates_max = _filtrer_et_formater_ordonnes(
        ordonnes=ordonnes,
        taille_max=taille_max,
        tokenizer=tokenizer,
        max_seq_len=max_seq_len,
        format_sortie=format_sortie,
        preprocess_fn=preprocess_fn,
    )

    jeux: Dict[int, Union[List[str], List[Dict[str, List[int]]]]] = {}
    stats: Dict[str, Any] = {
        "seed": seed,
        "nb_extraits_disponibles": len(ordonnes),
        "nb_sub_chunks_dans_max": sum(1 for it in items_max if it.get("rendu") == "sub_chunk"),
        "nb_secrets_masques_total": sum(item["nb_secrets_masques"] for item in extraits),
        "tailles": {},
    }

    out_path = Path(save_dir) if save_dir else None
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)

    for taille in tailles_triees:
        jeux[taille] = formates_max[:taille]
        sous_items = items_max[:taille]
        stats["tailles"][str(taille)] = {
            "demande": taille,
            "obtenu": len(jeux[taille]),
            "categories": _compter_categories(sous_items),
            "canaux": _compter_champ(sous_items, "canal"),
            "rendus": _compter_champ(sous_items, "rendu"),
        }
        if out_path is not None:
            fichier_jsonl = out_path / f"calibration_{taille}.jsonl"
            with fichier_jsonl.open("w", encoding="utf-8") as fh:
                for item in sous_items:
                    fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    if out_path is not None:
        (out_path / "calibration_stats.json").write_text(
            json.dumps(stats, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    return jeux


def _compter_categories(items: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    return _compter_champ(items, "categorie")


def _compter_champ(items: Sequence[Dict[str, Any]], champ: str) -> Dict[str, int]:
    compteur: Dict[str, int] = defaultdict(int)
    for item in items:
        compteur[str(item.get(champ, "mixte"))] += 1
    return dict(compteur)


def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="Export et verification des splits definitifs de calibration GPTQ (ILIACode Brique 2)"
    )
    parser.add_argument("--export", action="store_true", help="Genere et fige calibration_128/192/256.jsonl + manifeste")
    parser.add_argument("--verify", action="store_true", help="Verifie SHA-256, inclusion, hygiene et disjonction eval")
    parser.add_argument("--depot-dir", default=None, help="Chemin du depot B3 source (requis avec --export)")
    parser.add_argument("--output-dir", default=str(DEFAULT_CALIBRATION_DIR), help="Dossier cible des splits figes")
    parser.add_argument("--eval-dir", default=str(DEFAULT_EVAL_DATASETS_DIR), help="Dossier eval_datasets_gptq/ pour audit")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.export:
        if not args.depot_dir:
            parser.error("--depot-dir est requis avec --export.")
        manifest = exporter_splits_calibration_definitifs(
            depot_dir=args.depot_dir,
            output_dir=args.output_dir,
            eval_datasets_dir=args.eval_dir,
            seed=args.seed,
        )
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
    elif args.verify:
        rapport = verifier_integrite_splits_calibration(
            calib_dir=args.output_dir,
            eval_datasets_dir=args.eval_dir if Path(args.eval_dir).is_dir() else None,
        )
        print(json.dumps(rapport, ensure_ascii=False, indent=2))
    else:
        parser.print_help()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    _cli()
