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

import ast
import hashlib
import json
import logging
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from shared.config import BRIQUE2_CONFIG_PATH

logger = logging.getLogger(__name__)

CALIBRATION_SIZES: Tuple[int, ...] = (128, 192, 256)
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
    re.compile(r"(?i)\b((?:postgresql|postgres|redis|amqp|amqps|mysql|mongodb(?:\+srv)?)://)[^\s'\"`@]+@"),
    # Jetons prefixes connus (OpenAI, Hugging Face, GitHub, GitLab, Slack, AWS)
    re.compile(r"\b(?:sk|pk|hf|ghp|gho|glpat|xoxb|xoxp)-[A-Za-z0-9_\-]{12,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    # En-tete Bearer / JWT
    re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9\-._~+/]+=*"),
    # Affectations de variables sensibles (y compris prefixes comme ILIACODE_INTERNAL_API_KEY, SMTP_PASSWORD, etc.)
    re.compile(
        r"(?i)\b([A-Za-z0-9_-]*(?:api[_-]?key|secret[_-]?key|signing[_-]?secret|storage[_-]?secret|webhook[_-]?secret|gateway[_-]?key|password|passwd|mot_de_passe|cle_iliacode|token|secret))\s*([=:])\s*(['\"]?)[^\s'\",;]{6,}\3"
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
SourceType = Union[str, Path, Sequence[str]]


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
            return masquer_secrets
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
) -> Tuple[List[Dict[str, Any]], Union[List[str], List[Dict[str, List[int]]]]]:
    """Formate les candidats dans l'ordre jusqu'a obtenir `taille_max` extraits valides.

    Garantit que meme en mode `tokenized` (avec filtre `len(input_ids) >= min_tokens`),
    les prefixes `[:128]`, `[:192]`, `[:256]` ont exactement la taille demandee et
    conservent l'inclusion stricte `jeux[128] ⊂ jeux[192] ⊂ jeux[256]`.
    """
    mode = format_sortie
    if mode == "auto":
        mode = "tokenized" if tokenizer is not None else "text"

    if mode == "text":
        items_retenus = list(ordonnes[:taille_max])
        sorties = formater_pour_gptq(
            [it["texte"] for it in items_retenus],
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
                item["texte"],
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
    }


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
) -> Union[List[str], List[Dict[str, List[int]]]]:
    """Point d'entree principal pour construire un jeu de calibration de taille `n_samples`."""
    if n_samples <= 0:
        raise ValueError(f"n_samples doit etre strictement positif, recu : {n_samples}")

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
) -> Dict[int, Union[List[str], List[Dict[str, List[int]]]]]:
    """Construit simultanement les jeux de calibration pour plusieurs tailles (ex: 128, 192, 256).

    Les jeux sont strictement imbriques (`jeux[128] ⊂ jeux[192] ⊂ jeux[256]`) afin
    d'isoler proprement l'effet de la taille de calibration sur la perplexite GPTQ.
    """
    tailles_triees = sorted(set(int(t) for t in tailles))
    if not tailles_triees or tailles_triees[0] <= 0:
        raise ValueError("La liste `tailles` doit contenir des entiers strictement positifs.")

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
