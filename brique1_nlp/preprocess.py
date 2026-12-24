"""Point d'entrée unique de prétraitement NLP de la Brique 1.

Brique 1 (Étudiant 1.2) — module ``brique1_nlp/preprocess.py``.
Respecte exactement le contrat défini dans ``shared/FORMATS.txt``.
"""

from __future__ import annotations

import re
from typing import Any

from brique1_nlp.darija_norm import canonicaliser_darija
from brique1_nlp.texte import normaliser_unicode_arabe, reparer_mojibake

_ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06ff]")
_CODE_SIGNAL_RE = re.compile(r"[_\(\)\[\]\{\}:;=<>./\\`]")
_DIGIT_IN_WORD_RE = re.compile(r"[A-Za-z][379]|[379][A-Za-z]")


def estimer_fertilite(texte: str, tokenizer: Any = None) -> float:
    """Estime la fertilité (nombre moyen de tokens par mot).

    Si un ``tokenizer`` compatible Hugging Face (méthode ``encode``) est fourni,
    calcule la fertilité exacte. Sinon, renvoie une estimation déterministe basée
    sur la longueur moyenne des mots, l'écriture (arabe vs latin), les chiffres
    arabizi (``3``, ``7``, ``9``) et la présence de code.
    """
    mots = texte.split()
    if not mots:
        return 0.0

    if tokenizer is not None:
        ids = tokenizer.encode(texte, add_special_tokens=False)
        return round(len(ids) / len(mots), 2)

    tokens_estimes = 0.0
    for mot in mots:
        n = len(mot)
        nb_arabe = len(_ARABIC_CHAR_RE.findall(mot))
        if nb_arabe > 0:
            # L'arabe / darija arabe est typiquement plus fragmenté avant extension BPE
            tokens_estimes += max(1.0, n / 2.2)
        elif _DIGIT_IN_WORD_RE.search(mot):
            # Les mots arabizi avec chiffres (3lach, 7it, 9bel) coûtent ~2.3-2.8 tokens
            tokens_estimes += max(2.0, n / 2.1)
        elif _CODE_SIGNAL_RE.search(mot):
            # Identifiants snake_case, chemins, ponctuation de code
            morceaux = [p for p in re.split(r"([_\(\)\[\]\{\}:;=<>./\\`,]+)", mot) if p]
            tokens_estimes += sum(max(1.0, len(p) / 4.5) for p in morceaux)
        else:
            # Prose française / anglaise / latin
            tokens_estimes += max(1.0, n / 4.2)

    return round(tokens_estimes / len(mots), 2)


def preprocess(texte_brut: str, tokenizer: Any = None) -> dict[str, Any]:
    """Enchaîne nettoyage UTF-8/mojibake, normalisation arabe et canonicalisation darija.

    Retourne exactement les clés attendues par ``shared/FORMATS.txt`` :
    - ``texte_propre`` : texte après réparation mojibake + normalisation NFKC/arabe
    - ``texte_canonicalise`` : texte après canonicalisation darija/arabizi (code intact)
    - ``fertilite_estimee`` : nombre moyen estimé de tokens par mot (float)
    """
    if not isinstance(texte_brut, str):
        raise TypeError("texte_brut doit être une chaîne de caractères (str).")

    texte_propre = normaliser_unicode_arabe(reparer_mojibake(texte_brut))
    texte_canonicalise = canonicaliser_darija(texte_propre)
    fertilite = estimer_fertilite(texte_canonicalise, tokenizer=tokenizer)

    return {
        "texte_propre": texte_propre,
        "texte_canonicalise": texte_canonicalise,
        "fertilite_estimee": fertilite,
    }
