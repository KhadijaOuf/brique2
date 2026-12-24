"""Nettoyage texte, lecture UTF-8, réparation mojibake et normalisation Unicode/arabe.

Brique 1 (Étudiant 1.1) — module ``brique1_nlp/texte.py``.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Union

# Marqueurs typiques de mojibake UTF-8 décodé par erreur en Latin-1 / Windows-1252
_MOJIBAKE_RE = re.compile(
    r"(?:"
    r"Ã[\x80-\xbf\u0152-\u017e\u2013-\u203a\u02c6\u02dc\u20ac]"
    r"|Â[\x80-\xbf]"
    r"|â€[\x80-\xbf\u0152-\u017e\u2013-\u203a\u02c6\u02dc\u20ac\"'™œ]"
    r"|â[\x80-\x9f\u20ac\u0152\u017e]"
    r"|Ø[\x80-\xbf\u0152-\u017e\u2013-\u203a]"
    r"|Ù[\x80-\xbf\u0152-\u017e\u2013-\u203a]"
    r"|Ð[\x80-\xbf]"
    r"|Ñ[\x80-\xbf]"
    r")"
)

# Séquences de caractères représentables en Windows-1252 / Latin-1 (hors ASCII pur seul)
_CP1252_CHUNK_RE = re.compile(r"[\x80-\xff\u0152\u0153\u0160\u0161\u0178\u017d\u017e\u0192\u02c6\u02dc\u2013-\u201e\u2020-\u2022\u2026\u2030\u2039\u203a\u20ac\u2122]+")

# Caractères arabes à unifier
_ARABIC_CHAR_MAP = str.maketrans(
    {
        "\u0622": "\u0627",  # آ -> ا (alif madda)
        "\u0623": "\u0627",  # أ -> ا (alif hamza dessus)
        "\u0625": "\u0627",  # إ -> ا (alif hamza dessous)
        "\u0671": "\u0627",  # ٱ -> ا (alif wasla)
        "\u0649": "\u064a",  # ى -> ي (alif maqsura -> yaa)
        "\u06cc": "\u064a",  # ی (farsi yeh) -> ي
        "\u06a9": "\u0643",  # ک (keheh) -> ك
    }
)

# Diacritiques arabes (tashkeel), sukun, shadda, superscript alif, et tatweel
_ARABIC_DIACRITICS_RE = re.compile(
    r"[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06dc\u06df-\u06e8\u06ea-\u06ed\u0640]"
)


def _mojibake_score(texte: str) -> int:
    """Compte les marqueurs probables de mojibake dans une chaîne."""
    return len(_MOJIBAKE_RE.findall(texte))


def _try_decode_chunk(chunk: str, source_encoding: str) -> str | None:
    """Tente de ré-encoder un fragment en ``source_encoding`` puis de le décoder en UTF-8."""
    try:
        raw = chunk.encode(source_encoding)
        decoded = raw.decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return None
    if "\ufffd" in decoded:
        return None
    if any(ord(ch) < 32 and ch not in "\t\n\r" for ch in decoded):
        return None
    return decoded


def lire_utf8(chemin: Union[str, Path]) -> str:
    """Lit un fichier texte en UTF-8 avec repli Windows-1252 puis Latin-1.

    Supprime automatiquement le BOM UTF-8 s'il est présent.
    """
    path = Path(chemin)
    data = path.read_bytes()

    if data.startswith(b"\xef\xbb\xbf"):
        texte = data.decode("utf-8-sig")
    else:
        texte = None
        for encoding in ("utf-8", "cp1252", "latin-1"):
            try:
                texte = data.decode(encoding)
                break
            except UnicodeDecodeError:
                continue
        if texte is None:
            texte = data.decode("utf-8", errors="replace")

    return texte.replace("\r\n", "\n").replace("\r", "\n")


def reparer_mojibake(texte: str) -> str:
    """Répare les séquences mojibake courantes (ex. ``crÃ©Ã©`` → ``créé``).

    Gère aussi les textes mixtes (ex. français cassé mélangé à de l'arabe valide
    ou du code Python) et le double encodage, sans altérer le texte UTF-8 sain.
    """
    if not texte or _mojibake_score(texte) == 0:
        return texte

    courant = texte
    for _ in range(2):
        score_avant = _mojibake_score(courant)
        if score_avant == 0:
            break

        # 1) Essai sur la chaîne entière si encodable dans l'encodage d'origine
        ameliore = False
        for enc in ("cp1252", "latin-1"):
            candidat = _try_decode_chunk(courant, enc)
            if candidat is not None and _mojibake_score(candidat) < score_avant:
                courant = candidat
                ameliore = True
                break
        if ameliore:
            continue

        # 2) Essai ciblé par segments non-ASCII (pour textes mixtes valide + mojibake)
        def _replace_segment(match: re.Match[str]) -> str:
            seg = match.group(0)
            seg_score = _mojibake_score(seg)
            if seg_score == 0:
                return seg
            for enc in ("cp1252", "latin-1"):
                candidat = _try_decode_chunk(seg, enc)
                if candidat is not None and _mojibake_score(candidat) < seg_score:
                    return candidat
            return seg

        candidat_mixte = _CP1252_CHUNK_RE.sub(_replace_segment, courant)
        if candidat_mixte != courant and _mojibake_score(candidat_mixte) < score_avant:
            courant = candidat_mixte
        else:
            break

    return courant


def normaliser_unicode_arabe(texte: str, normaliser_taa_marbouta: bool = False) -> str:
    """Applique la normalisation Unicode NFKC et unifie les variantes arabes.

    Actions réalisées :
    - ``unicodedata.normalize("NFKC", texte)`` (recomposition des accents, formes de compatibilité)
    - Suppression des diacritiques arabes (tashkeel) et du tatweel (``ـ``)
    - Unification des alifs (``أ``, ``إ``, ``آ``, ``ٱ`` → ``ا``) et de ``ى`` → ``ي``
    - Optionnellement ``ة`` → ``ه`` si ``normaliser_taa_marbouta=True``
    - Suppression des caractères de contrôle invisibles (zero-width joiner/space)
    """
    if not texte:
        return texte

    resultat = unicodedata.normalize("NFKC", texte)
    resultat = _ARABIC_DIACRITICS_RE.sub("", resultat)
    resultat = resultat.translate(_ARABIC_CHAR_MAP)

    if normaliser_taa_marbouta:
        resultat = resultat.replace("\u0629", "\u0647")

    # Supprime les marqueurs directionnels / zero-width parasites sans toucher \n \r \t
    resultat = re.sub(r"[\u200b\u200c\u200d\u200e\u200f\ufeff]", "", resultat)
    return resultat
