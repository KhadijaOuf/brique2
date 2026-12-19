"""Brique 2 (Etudiant 2.1) — Preparation des donnees de calibration GPTQ manuelle.

Ce module fournit uniquement les fonctions parametrees pour construire les jeux de
calibration (128, 192 et 256 extraits) a partir du futur depot d'entreprise livre
par la Brique 3 (`depot_entreprise/`) ou de tout corpus passe en parametre.

Garanties :
- Aucune donnee metier codee en dur : le chemin `depot_dir` ou la liste `textes`
  est injecte au moment de l'appel.
- Exclusion automatique des dossiers confidentiels (ex: `deploiement/`).
- Passage obligatoire de chaque extrait par `masquer_secrets` de Brique 5
  (`brique5_sec_eval/hygiene.py`), avec repli regex securise si B5 n'est pas
  encore implementee.
- Reproductibilite imbriquee : l'echantillon 128 est inclus dans 192, lui-meme
  inclus dans 256, pour une comparaison scientifique rigoureuse.
"""

from __future__ import annotations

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

# Motifs regex de secours utilises UNIQUEMENT si brique5_sec_eval.hygiene.masquer_secrets
# n'est pas encore disponible dans le depot.
_FALLBACK_SECRET_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"-----BEGIN [A-Z ]+ PRIVATE KEY-----[\s\S]*?-----END [A-Z ]+ PRIVATE KEY-----"),
    re.compile(r"\b(?:sk|pk|hf|ghp|gho|glpat|xoxb|xoxp)-[A-Za-z0-9_\-]{12,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9\-._~+/]+=*"),
    re.compile(
        r"(?i)\b(api[_-]?key|secret[_-]?key|password|passwd|mot_de_passe|cle_iliacode|token)\s*([=:])\s*['\"]?[^\s'\",;]{6,}['\"]?"
    ),
)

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
        if pattern.groups >= 2:
            resultat, n = pattern.subn(r"\1\2[SECRET_MASQUE]", resultat)
        elif pattern.groups == 1:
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


def _inferer_categorie(chemin: Path) -> str:
    """Classe un fichier en categorie ('code', 'docs', 'tickets') pour un echantillonnage equilibre."""
    suffix = chemin.suffix.lower()
    nom_lower = str(chemin).lower()
    if suffix == ".py":
        return "code"
    if "ticket" in nom_lower or "darija" in nom_lower or suffix in (".json", ".jsonl"):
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
            # Recouvrement sur la fin du segment precedent
            buffer = buffer[-overlap_chars:] + ligne if overlap_chars > 0 else ligne
        else:
            buffer += ligne

    if len(buffer.strip()) >= min_chars:
        segments.append(buffer.strip())

    # Cas d'une ligne unique tres longue sans retour a la ligne
    if not segments and len(texte) >= min_chars:
        step = max(min_chars, max_chars - overlap_chars)
        for debut in range(0, len(texte), step):
            morceau = texte[debut : debut + max_chars].strip()
            if len(morceau) >= min_chars:
                segments.append(morceau)
    return segments


def _extraire_textes_fichier(chemin: Path) -> List[str]:
    """Lit un fichier (.py, .md, .txt, .json, .jsonl) et retourne ses textes bruts."""
    contenu = chemin.read_text(encoding="utf-8", errors="replace").strip()
    if not contenu:
        return []

    suffix = chemin.suffix.lower()
    if suffix == ".jsonl":
        sorties: List[str] = []
        for ligne in contenu.splitlines():
            ligne = ligne.strip()
            if not ligne:
                continue
            try:
                obj = json.loads(ligne)
            except json.JSONDecodeError:
                sorties.append(ligne)
                continue
            if isinstance(obj, str):
                sorties.append(obj)
            elif isinstance(obj, dict):
                if "text" in obj and isinstance(obj["text"], str):
                    sorties.append(obj["text"])
                elif "content" in obj and isinstance(obj["content"], str):
                    sorties.append(obj["content"])
                elif "messages" in obj and isinstance(obj["messages"], list):
                    blocs = [
                        f"{m.get('role', 'user')}: {m.get('content', '')}"
                        for m in obj["messages"]
                        if isinstance(m, dict)
                    ]
                    sorties.append("\n".join(blocs))
                else:
                    sorties.append(json.dumps(obj, ensure_ascii=False))
        return sorties

    if suffix == ".json":
        try:
            obj = json.loads(contenu)
            if isinstance(obj, list):
                return [
                    item if isinstance(item, str) else json.dumps(item, ensure_ascii=False)
                    for item in obj
                ]
        except json.JSONDecodeError:
            pass
        return [contenu]

    return [contenu]


def collecter_extraits_depot(
    depot_dir: Union[str, Path],
    extensions: Sequence[str] = DEFAULT_EXTENSIONS,
    exclude_dirs: Sequence[str] = DEFAULT_EXCLUDED_DIRS,
    max_chars: int = 3200,
    overlap_chars: int = 256,
    min_chars: int = 64,
    masquer_secrets_actif: bool = True,
    sanitizer: Optional[SanitizerFn] = None,
) -> List[Dict[str, Any]]:
    """Collecte, decoupe, dedoublonne et assainit tous les extraits d'un depot B3.

    Parametres
    ----------
    depot_dir:
        Chemin vers le depot d'entreprise (ex: `brique3_rag/depot_entreprise/`
        ou `/kaggle/input/depot-entreprise` une fois livre par B3).
    extensions:
        Extensions de fichiers retenues.
    exclude_dirs:
        Noms de sous-dossiers exclus (par defaut `deploiement/` pour eviter
        d'injecter des donnees confidentielles dans les poids quantifies).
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

    fichiers: List[Path]
    if racine.is_file():
        fichiers = [racine]
    else:
        fichiers = sorted(
            p
            for p in racine.rglob("*")
            if p.is_file()
            and p.suffix.lower() in ext_set
            and not any(part.lower() in excl_set for part in p.relative_to(racine).parts[:-1])
        )

    extraits: List[Dict[str, Any]] = []
    vus: set[str] = set()

    for fichier in fichiers:
        rel_source = fichier.name if racine.is_file() else fichier.relative_to(racine).as_posix()
        categorie = _inferer_categorie(fichier)
        for bloc_brut in _extraire_textes_fichier(fichier):
            for segment in _decouper_texte_fenetre(
                bloc_brut,
                max_chars=max_chars,
                overlap_chars=overlap_chars,
                min_chars=min_chars,
            ):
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
                        "id": f"{categorie}_{len(extraits):04d}_{empreinte[:6]}",
                        "source": rel_source,
                        "categorie": categorie,
                        "texte": texte_propre,
                        "nb_secrets_masques": nb_masques,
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
                    "source": f"in_memory_{idx}",
                    "categorie": "mixte",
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
    """Si le depot a moins de `cible` segments initiaux, decoupe plus finement sans dupliquer."""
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
                        "source": item["source"],
                        "categorie": item["categorie"],
                        "texte": morceau,
                        "nb_secrets_masques": 0,
                    }
                )
                if len(enrichis) >= cible:
                    break
    return enrichis


def ordonner_extraits_stratifies(
    extraits: Sequence[Dict[str, Any]],
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Ordonne les extraits de facon deterministe et equilibree (round-robin par categorie).

    Garantit que prendre les N premiers extraits pour N=128, N=192, N=256 conserve
    un melange representatif (code + docs + tickets/darija) et la propriete
    d'inclusion stricte : `echantillon(128) ⊂ echantillon(192) ⊂ echantillon(256)`.
    """
    rng = random.Random(seed)
    groupes: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for item in extraits:
        groupes[item.get("categorie", "mixte")].append(item)

    cles = sorted(groupes.keys())
    for cle in cles:
        rng.shuffle(groupes[cle])

    ordonnes: List[Dict[str, Any]] = []
    index_par_cle = {cle: 0 for cle in cles}
    while True:
        progression = False
        for cle in cles:
            idx = index_par_cle[cle]
            if idx < len(groupes[cle]):
                ordonnes.append(groupes[cle][idx])
                index_par_cle[cle] = idx + 1
                progression = True
        if not progression:
            break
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
) -> Union[List[str], List[Dict[str, List[int]]]]:
    """Point d'entree principal pour construire un jeu de calibration de taille `n_samples`.

    Parametres
    ----------
    source:
        Chemin du dossier `depot_entreprise/` (B3), chemin d'un fichier `.jsonl`/`.json`,
        ou sequence Python de chaines de caracteres.
    n_samples:
        Nombre d'extraits cibles (128, 192 ou 256 recommandes).
    tokenizer:
        Tokenizer Hugging Face optionnel pour tronquer/tokeniser a `max_seq_len`.
    """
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
        )
    else:
        extraits = collecter_extraits_depuis_textes(
            textes=source,
            max_chars=max_chars,
            min_chars=min_chars,
            masquer_secrets_actif=masquer_secrets_actif,
            sanitizer=sanitizer,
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
    selection = [item["texte"] for item in ordonnes[:n_samples]]
    return formater_pour_gptq(
        selection,
        tokenizer=tokenizer,
        max_seq_len=max_seq_len,
        format_sortie=format_sortie,
    )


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
        )
    else:
        extraits = collecter_extraits_depuis_textes(
            textes=source,
            max_chars=max_chars,
            min_chars=min_chars,
            masquer_secrets_actif=masquer_secrets_actif,
            sanitizer=sanitizer,
        )

    if not extraits:
        raise ValueError("Aucun extrait exploitable trouve dans la source de calibration.")

    extraits = _augmenter_par_sous_decoupage(extraits, cible=taille_max, min_chars=min_chars)
    ordonnes = ordonner_extraits_stratifies(extraits, seed=seed)
    textes_ordonnes = [item["texte"] for item in ordonnes]

    jeux: Dict[int, Union[List[str], List[Dict[str, List[int]]]]] = {}
    stats: Dict[str, Any] = {
        "seed": seed,
        "nb_extraits_disponibles": len(textes_ordonnes),
        "nb_secrets_masques_total": sum(item["nb_secrets_masques"] for item in extraits),
        "tailles": {},
    }

    out_path = Path(save_dir) if save_dir else None
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)

    for taille in tailles_triees:
        sous_textes = textes_ordonnes[:taille]
        jeux[taille] = formater_pour_gptq(
            sous_textes,
            tokenizer=tokenizer,
            max_seq_len=max_seq_len,
            format_sortie=format_sortie,
        )
        stats["tailles"][str(taille)] = {
            "demande": taille,
            "obtenu": len(jeux[taille]),
            "categories": _compter_categories(ordonnes[:taille]),
        }
        if out_path is not None:
            fichier_jsonl = out_path / f"calibration_{taille}.jsonl"
            with fichier_jsonl.open("w", encoding="utf-8") as fh:
                for item in ordonnes[:taille]:
                    fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    if out_path is not None:
        (out_path / "calibration_stats.json").write_text(
            json.dumps(stats, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    return jeux


def _compter_categories(items: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    compteur: Dict[str, int] = defaultdict(int)
    for item in items:
        compteur[item.get("categorie", "mixte")] += 1
    return dict(compteur)
