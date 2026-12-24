"""Canonicalisation des graphies (cours NLP, séance 9, page 11).

Brique 1 — module ``brique1_nlp/darija_norm.py``.

Hors du code, chaque mot passe par quatre règles générales, dans cet ordre :
1. minuscules ; 2. 3 lettres égales ou plus -> 1 ; 3. « sh » -> « ch » ;
4. retrait des signes de prononciation arabes.
Ressortent tels quels : les mots du lexique protégé (50 000 mots les plus fréquents
du français et de l'anglais, fichier ``lexique_protege.txt``) et les identifiants de code.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

LEXIQUE_PATH = Path(__file__).resolve().parent / "lexique_protege.txt"

# Segments jamais modifiés
_PROTEGE_RE = re.compile(
    r"```[\s\S]*?```"  # blocs de code
    r"|`[^`\n]+`"  # code entre backticks
    r"|(?:https?://|www\.)[^\s<>\"')]+"  # adresses web
    r"|[\w.+\-]+@[\w\-]+\.[\w.\-]+"  # adresses e-mail
    r"|(?<!\w)(?:[\w.\-]+/)+[\w.\-]+"  # chemins
    r"|\b[\w\-]+\.(?:py|js|ts|tsx|jsx|json|jsonl|md|txt|yaml|yml|toml|ini|cfg|csv|sql|sh|ipynb|env)\b"
)

# Lignes de code non entourées de ``` : indentées ou commençant comme du Python
_LIGNE_CODE_RE = re.compile(
    r"^(?: {4}|\t)"
    r"|^\s*(?:(?:def|class) \w+.*[(:]|import \w+\s*$|from [\w.]+ import |return\b.*[\[\](){}'\"=_]"
    r"|assert .*[=(]|(?:if|for|while|with|elif|except)\b.*:\s*$|(?:try|else|finally):|@\w+|#)"
)

# Un mot : lettres (avec accents), chiffres, tiret bas et signes arabes
_MOT_RE = re.compile(r"[\w\u064b-\u065f\u0670]+")
_REPETITION_RE = re.compile(r"([^\W\d_])\1{2,}")
_SIGNES_ARABES_RE = re.compile(r"[\u064b-\u065f\u0670\u0640]")


@lru_cache(maxsize=1)
def lexique_protege() -> frozenset[str]:
    return frozenset(LEXIQUE_PATH.read_text(encoding="utf-8").split())


def _est_identifiant(mot: str) -> bool:
    """Tiret bas, ou majuscule après le premier caractère (getTicket, USE_MOCKS, API)."""
    # Un mot tout en majuscules avec 3 lettres répétées (WAAACH) n'est pas un identifiant
    if mot.isupper() and _REPETITION_RE.search(mot.lower()):
        return False
    return "_" in mot or any(c.isupper() for c in mot[1:])


def _plier_mot(mot: str) -> str:
    if _est_identifiant(mot) or mot.lower() in lexique_protege():
        return mot
    mot = mot.lower()
    mot = _REPETITION_RE.sub(r"\1", mot)
    mot = mot.replace("sh", "ch")
    return _SIGNES_ARABES_RE.sub("", mot)


def canonicaliser_darija(texte: str) -> str:
    """Plie les graphies d'un texte sans toucher au code, au français ni à l'anglais."""
    if not texte:
        return texte

    gardes: list[str] = []

    def _garder(m: re.Match[str]) -> str:
        gardes.append(m.group(0))
        return f"\x00{len(gardes) - 1}\x00"

    texte = _PROTEGE_RE.sub(_garder, texte)
    lignes = []
    for ligne in texte.splitlines(keepends=True):
        if not _LIGNE_CODE_RE.match(ligne):
            morceaux = re.split(r"(\x00\d+\x00)", ligne)
            ligne = "".join(
                p if p.startswith("\x00") else _MOT_RE.sub(lambda m: _plier_mot(m.group(0)), p)
                for p in morceaux
            )
        lignes.append(ligne)
    return re.sub(r"\x00(\d+)\x00", lambda m: gardes[int(m.group(1))], "".join(lignes))
