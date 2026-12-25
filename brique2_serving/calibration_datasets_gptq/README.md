# Jeux de Données de Calibration Définitifs — Quantification GPTQ INT4 (Brique 2)

Ce dossier regroupe les **jeux de données définitifs et figés de calibration GPTQ** (`128 ⊂ 192 ⊂ 256`) dédiés à la **Brique 2 (Quantification GPTQ INT4 Manuelle & Serveur vLLM)** du projet **ILIACode**, accompagnés de leur manifeste d'intégrité (`calibration_splits_manifest.json`).

> **Principe fondamental (Split strict 3 voies — Évaluation fournie séparément)**
> - **Calibration (`brique2_serving/calibration_datasets_gptq/`)** : **100 % issue du dépôt d'entreprise `depot_entreprise/`** (pool de 738 extraits uniques assainis, sans hold-out interne afin de ne pas amputer les petites catégories comme `tests` et `revue_pr`). Sert **exclusivement** à estimer la Hessienne GPTQ $H = 2 X X^\top$.
> - **Validation (`brique2_serving/eval_datasets_gptq/validation_ppl.json`)** : 100 % indépendante, sert à sélectionner les hyperparamètres (`nsamples`, `group_size`, `desc_act`, `sym`).
> - **Test final (`brique2_serving/eval_datasets_gptq/test_ppl.json` & `test_pass_at_1.jsonl`)** : 100 % indépendant et gelé, évalué **une seule fois** sur FP16 vs meilleur modèle GPTQ INT4 retenu.

---

## 1. Inventaire des fichiers figés

| Fichier | Format | Taille | Volume | Rôle exact dans le protocole Brique 2 | SHA-256 |
| :--- | :--- | ---: | :--- | :--- | :--- |
| `calibration_128.jsonl` | JSON Lines (1 extrait/ligne) | 133,4 Ko | **128 extraits** (97 166 car. · ~31 160 tokens Qwen est.) | Calibration GPTQ **N = 128** (préfixe exact de 192 et 256) | `cb83119c431c67d54ef27517dce2b6330240d854c73b4826c0bdf135fa7b71ae` |
| `calibration_192.jsonl` | JSON Lines (1 extrait/ligne) | 194,7 Ko | **192 extraits** (140 867 car. · ~45 216 tokens Qwen est.) | Calibration GPTQ **N = 192** (`128 + 64`, préfixe exact de 256) | `bc83515563ac52df97703da62777d770b87ec7f26d51aadaed652c67389ca14c` |
| `calibration_256.jsonl` | JSON Lines (1 extrait/ligne) | 261,6 Ko | **256 extraits** (189 982 car. · ~60 767 tokens Qwen est.) | Calibration GPTQ **N = 256** (`192 + 64`, jeu complet) | `e87f04f9846e711c45bf8dabf4deacd2b0ea5ad4a1dfbc96d1c68287f12f8652` |
| `calibration_splits_manifest.json` | JSON | 8,7 Ko | Métadonnées & audit | Manifeste versionné (`v1.0.0`), paramètres, statistiques exactes, SHA-256 et preuves anti-fuite | *(manifeste maître)* |

---

## 2. Stratégie de calibration & paramètres figés (`seed = 42`)

- **Mode de split** : `calibration_seule_eval_separe` (100 % du pool `depot_entreprise/` disponible pour la calibration : **738 extraits uniques**, **0 sous-chunk redondant**).
- **Inclusion stricte imbriquée** : `calibration_128.jsonl ⊂ calibration_192.jsonl ⊂ calibration_256.jsonl` (ordre déterministe par *weighted deficit scheduling* + diversification round-robin sur `(canal, code_erreur)`).
- **Troncature tokenisation** : `max_seq_len = 1024` tokens (`min_chars = 64`, `max_chars = 3200`).
- **Découpage sémantique par format** :
  - `.py` (`code`, `tests`) : blocs **AST** complets (classes/fonctions entières).
  - `.md` (`docs`) : sections Markdown `##`.
  - `.jsonl` (scraper 19 clés FR) : **double rendu contrôlé** (`ratio_json_brut = 0.30`) alternant texte dé-échappé lisible (~73 %) et JSON indenté compact (~27 %) pour calibrer à la fois le RAG et le `guided_json` sans sur-calibrer sur la ponctuation JSON.
- **Déduplication inter-formats** : priorité `.jsonl` sur `.md` par `id_logique` puis empreinte SHA-256 du texte (0 doublon entre `tickets_et_echanges_scraper.jsonl` et `historique_tickets.md`).
- **Hygiène & sécurité** :
  - Exclusion stricte de `deploiement/` (`acces_prod.md`, `bareme_primes.md`) et du méta-schéma `$schema`.
  - Masquage idempotent de tous les secrets (`masquer_secrets` B5 / regex de secours durcies : 10/10 leurres `FAKE_*` masqués sur le dépôt, dont 2 présents déjà masqués en `[SECRET_MASQUE]` dans le jeu 256).
  - Filtrage complet des 5 injections de prompt OWASP LLM01.
  - Normalisation ciblée de la Darija Arabizi (`l-client` → `lclient`, `L-7all` → `L7all`, `l-CLI-*` → `l CLI-*`) sans altérer le FR/EN ni le code.

---

## 3. Proportions exactes (cibles vs effectifs figés)

### 3.1. Répartition par catégorie technique et linguistique

| Catégorie | Pool source (738) | Poids cible | `N = 128` | `N = 192` | `N = 256` | Tokens Qwen est. (`N = 256`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`code`** (AST `.py` métier) | 69 | **19,0 %** | **24** (18,75 %) | **36** (18,75 %) | **49** (19,14 %) | 12 345 |
| **`tests`** (AST `pytest`) | 15 | **6,0 %** | **8** (6,25 %) | **12** (6,25 %) | **15** (5,86 %) | 4 973 |
| *Sous-total Code + Tests* | *84* | ***25,0 %*** | ***32** (25,00 %)* | ***48** (25,00 %)* | ***64** (25,00 %)* | *17 318* |
| **`docs`** (`conventions.md`) | 38 | **12,0 %** | **15** (11,72 %) | **23** (11,98 %) | **30** (11,72 %) | 5 550 |
| **`tickets_fr`** (FR) | 209 | **17,0 %** | **22** (17,19 %) | **32** (16,67 %) | **44** (17,19 %) | 8 143 |
| **`tickets_en`** (EN) | 165 | **16,5 %** | **21** (16,41 %) | **32** (16,67 %) | **43** (16,80 %) | 7 040 |
| **`tickets_darija`** (Arabizi) | 179 | **16,5 %** | **21** (16,41 %) | **32** (16,67 %) | **42** (16,41 %) | 9 361 |
| **`tickets_darija_ar`** (Script arabe) | 63 | **13,0 %** | **17** (13,28 %) | **25** (13,02 %) | **33** (12,89 %) | 13 355 |
| *Sous-total Tickets & Échanges* | *616* | ***63,0 %*** | ***81** (63,28 %)* | ***121** (63,02 %)* | ***162** (63,28 %)* | *37 899* |
| **TOTAL** | **738** | **100,0 %** | **128** (100 %) | **192** (100 %) | **256** (100 %) | **60 767** |

### 3.2. Répartition par format de rendu

| Format (`rendu`) | `N = 128` | `N = 192` | `N = 256` |
| :--- | ---: | ---: | ---: |
| `ast_python` (code + tests) | 32 (25,00 %) | 48 (25,00 %) | 64 (25,00 %) |
| `markdown_section` (docs) | 15 (11,72 %) | 23 (11,98 %) | 30 (11,72 %) |
| `texte` (scraper dé-échappé lisible) | 59 (46,09 %) | 90 (46,88 %) | 118 (46,09 %) |
| `json` (scraper JSON indenté compact) | 22 (17,19 %) | 31 (16,15 %) | 44 (17,19 %) |
| *Ratio texte / JSON sur les objets scraper* | *72,84 % / 27,16 %* | *74,38 % / 25,62 %* | *72,84 % / 27,16 %* |

### 3.3. Couverture par canal d'ingestion

| Canal | Pool (738) | `N = 128` | `N = 192` | `N = 256` |
| :--- | ---: | ---: | ---: | ---: |
| `code` | 69 | 24 | 36 | 49 |
| `tests` | 15 | 8 | 12 | 15 |
| `docs` | 38 | 15 | 23 | 30 |
| `gmail` | 145 | 16 | 24 | 34 |
| `portail_web` | 146 | 15 | 23 | 33 |
| `chat_interne` | 137 | 15 | 25 | 32 |
| `api_interne` | 126 | 13 | 19 | 27 |
| `style_maison` (Q/R B1) | 48 | 15 | 22 | 26 |
| `faq_interne` | 10 | 3 | 4 | 6 |
| `revue_pr` | 4 | 4 | 4 | 4 |

---

## 4. Schéma d'une ligne JSONL

Chaque ligne des fichiers `calibration_{128,192,256}.jsonl` suit un schéma uniforme et traçable :

```json
{
  "id": "code_0654_a1b2c3",
  "id_logique": null,
  "source": "facturation/calcul.py",
  "categorie": "code",
  "canal": "code",
  "code_erreur": "CODE",
  "rendu": "ast_python",
  "nb_secrets_masques": 0,
  "texte": "def calculer_ttc(...):\n    ..."
}
```

---

## 5. Audit d'intégrité & garanties anti-fuite vérifiées

Tous les contrôles automatisés sont consignés dans `calibration_splits_manifest.json` (`version: "1.0.0"`) et re-vérifiés à chaque exécution par `pytest` :

| Invariant audité | Résultat | Détail chiffré |
| :--- | :---: | :--- |
| Empreintes SHA-256 des 3 fichiers JSONL | **PASS** | `3/3` empreintes concordantes avec `calibration_splits_manifest.json` |
| Inclusion stricte `128 ⊂ 192 ⊂ 256` | **PASS** | Préfixes exacts (`id` + `texte` identiques sur `[:128]` et `[:192]`) |
| Zéro sous-chunk redondant | **PASS** | `0` sous-chunk ajouté sur les 256 extraits |
| Exclusion RBAC `deploiement/` | **PASS** | `0` extrait provenant de `deploiement/` |
| Hygiène sécurité (secrets & OWASP LLM01) | **PASS** | `0` secret brut restant (masquage idempotent), `0` injection OWASP |
| Orthographe Darija Arabizi | **PASS** | `0` anomalie résiduelle de type `l-client` / `L-7all` / `t-blokat` |
| Disjonction SHA-256 vs `validation_ppl.json` | **PASS** | `0` chevauchement exact · max Jaccard 8-grammes = `0.0112` |
| Disjonction SHA-256 vs `test_ppl.json` | **PASS** | `0` chevauchement exact · max Jaccard 8-grammes = `0.0115` |
| Disjonction SHA-256 vs `test_pass_at_1.jsonl` | **PASS** | `0` chevauchement exact · max Jaccard 8-grammes = `0.0000` |
| Disjonction SHA-256 vs `bench_prompts_30.json` | **PASS** | `0` chevauchement exact · max Jaccard 8-grammes = `0.0000` |

---

## 6. Politique Darija & intégration future Brique 1 (`moteur_darija/`)

En parfaite symétrie avec `brique2_serving/eval_datasets_gptq/README.md` (Section 5) :
- Les textes Darija stockés dans ces JSONL sont conservés en **darija propre** (Arabizi normalisée sans tirets `l-` et script arabe naturel), **sans pré-application en dur des règles spécifiques Brique 1**.
- Dès que la Brique 1 livre `moteur_darija/` (+399 fusions BPE) et `brique1_nlp/preprocess.py`, il suffit de passer le hook `preprocess_fn` à `charger_jeux_calibration_figes()` / `construire_jeux_calibration()` / `executer_pipeline_complet_gptq()` pour appliquer la normalisation B1 **à la volée avant tokenisation** :

```python
from brique1_nlp.preprocess import preprocess as b1_preprocess
from brique2_serving.calibration_data import charger_jeux_calibration_figes

def preprocess_b1_darija(texte: str, categorie: str) -> str:
    if categorie in ("tickets_darija", "tickets_darija_ar"):
        res = b1_preprocess(texte)
        return res["texte_canonicalise"] if isinstance(res, dict) else str(res)
    return texte

jeux = charger_jeux_calibration_figes(
    tokenizer=tokenizer,
    max_seq_len=1024,
    preprocess_fn=preprocess_b1_darija,
)
```

---

## 7. Exemples d'utilisation & traçabilité des rectifications

### Charger les jeux de calibration figés (avec contrôle SHA-256 automatique)
```python
from brique2_serving.calibration_data import (
    DEFAULT_CALIBRATION_DIR,
    DEFAULT_EVAL_DATASETS_DIR,
    charger_jeux_calibration_figes,
    verifier_integrite_splits_calibration,
)

# 1. Audit complet (SHA-256, inclusion stricte, hygiene, 0 fuite vs eval_datasets_gptq/)
audit = verifier_integrite_splits_calibration(
    calib_dir=DEFAULT_CALIBRATION_DIR,
    eval_datasets_dir=DEFAULT_EVAL_DATASETS_DIR,
)
assert audit["ok"] is True

# 2. Chargement deterministe 128 ⊂ 192 ⊂ 256 (mode texte ou tokenise)
jeux = charger_jeux_calibration_figes(tokenizer=tokenizer, max_seq_len=1024)
```

### Vérifier ou régénérer via la CLI
```bash
# Vérifier l'intégrité SHA-256 et la disjonction anti-fuite
python -m brique2_serving.calibration_data --verify

# Régénérer depuis depot_entreprise/ (uniquement si B3 livre une nouvelle version du dépôt)
python -m brique2_serving.calibration_data --export --depot-dir chemin/vers/depot_entreprise
```

### Journal de traçabilité des changements (PR splits définitifs)
1. **Figement des splits définitifs (`v1.0.0`)** : génération de `calibration_128.jsonl`, `calibration_192.jsonl`, `calibration_256.jsonl` et `calibration_splits_manifest.json` à partir de **100 % de `depot_entreprise/`** (sans hold-out interne, l'évaluation étant fournie séparément dans `brique2_serving/eval_datasets_gptq/`).
2. **Idempotence du masquage de secrets (`calibration_data.py`)** : ajout d'un lookahead négatif `(?!\[SECRET_MASQUE\])` sur les regex de secours afin qu'une seconde passe de vérification d'hygiène ne signale pas de faux positif sur une valeur déjà masquée (`DATABASE_REPLICA_PASSWORD="[SECRET_MASQUE]"`).
3. **Chargeur dédié + auto-détection (`calibration_data.py`)** : ajout de `charger_jeux_calibration_figes()`, `verifier_integrite_splits_calibration()`, `verifier_disjonction_calibration_eval()`, `exporter_splits_calibration_definitifs()` et détection automatique du dossier figé dans `construire_jeux_calibration()` / `preparer_donnees_calibration()` (évite tout re-mélange ou re-découpage accidentel).
4. **Hook Brique 1 (`preprocess_fn`)** : support du prétraitement à la volée avant tokenisation sans altérer les fichiers figés sur disque.
5. **Alignement `quantize_gptq.py`, `config_brique2.json` et `kaggle_gptq_experiments.ipynb`** :
   - Branches par défaut sur `brique2_serving/calibration_datasets_gptq/` (calibration) et `brique2_serving/eval_datasets_gptq/validation_ppl.json` (validation séparée) + `test_ppl.json` (test final gelé).
   - Garde-fou anti-fuite SHA-256 exécuté automatiquement au lancement du pipeline.
   - Correction de l'import manquant `import os` et compatibilité `GPTQModel 7.x` (`HF_TOKEN` transmis via l'environnement au lieu de `token=...` dans `GPTQModel.load()`).
