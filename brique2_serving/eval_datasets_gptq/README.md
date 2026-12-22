# Jeux de Données d'Évaluation — Quantification GPTQ & Serving vLLM (Brique 2)

Ce dossier regroupe les **jeux de données indépendants de validation, de test et de benchmark** dédiés à la **Brique 2 (Quantification GPTQ INT4 & Serving vLLM)** du projet **ILIACode**.

> **Principe fondamental (Split strict 3 voies sans fuite de données)**
> Aucun extrait de ce dossier ne provient de `depot_entreprise/` (Brique 3). Les données de `depot_entreprise/` servent **exclusivement à la calibration GPTQ** (`128 ⊂ 192 ⊂ 256`), tandis que les fichiers de ce dossier assurent une sélection d'hyperparamètres non biaisée (**Validation**) et une évaluation finale indépendante (**Test PPL**, **`pass@1` exécutable**, **Benchmark vLLM**).

---

## 1. Inventaire des fichiers

| Fichier | Format | Taille | Volume | Rôle exact dans le protocole Brique 2 | SHA-256 |
| :--- | :--- | ---: | :--- | :--- | :--- |
| `validation_ppl.json` | JSON (`dict[str, list[str]]`) | 47,1 Ko | **88 textes** (~13 197 tokens Qwen est.) | **Validation** : comparaison et sélection des hyperparamètres GPTQ (`nsamples`, `group_size`, `desc_act`, `sym`) | `67ae7d9699f11f20d978212a58b6870f77cac3c33876412b927b35c2ef8cd10f` |
| `test_ppl.json` | JSON (`dict[str, list[str]]`) | 64,2 Ko | **118 textes** (~18 002 tokens Qwen est.) | **Test final (gelé)** : mesure finale de perplexité **une seule fois** (FP16 vs meilleur modèle GPTQ INT4 retenu) | `7310709df40c32f861466fc524d81df29bc50a2545c69dc4f459edfc077e36d8` |
| `test_pass_at_1.jsonl` | JSON Lines (1 tâche/ligne) | 64,8 Ko | **40 tâches Python** exécutables | **Test fonctionnel (`pass@1`)** : vérifie que la quantification INT4 ne dégrade pas la génération de code exécutable | `97ac684cf763dbd51bceea46fce341df9e336599e6897492cee18022684b8c8f` |
| `bench_prompts_30.json` | JSON (`list[dict]`) | 16,0 Ko | **30 prompts** réalistes | **Benchmark vLLM (`bench_30req.py`)** : latence, débit (tokens/s), 1 vs 30 requêtes simultanées, `guided_json` | `472e7a2c081279f41218745908ce88b71bad8fd14054bdd5d049661e25670d4b` |
| `eval_splits_manifest.json` | JSON | 3,6 Ko | Métadonnées & audit | Manifeste versionné (`v1.0.0`), statistiques par catégorie, empreintes SHA-256 et preuves d'audit | *(manifeste maître)* |

---

## 2. Séparation stricte des rôles (Anti-Data-Leakage)

```text
depot_entreprise/ (Brique 3 — NON commité)
    └── Calibration GPTQ uniquement (128 ⊂ 192 ⊂ 256, calcul de la Hessienne H = 2 X X^T)

brique2_serving/eval_datasets_gptq/ (CE DOSSIER — 100 % indépendant)
    ├── validation_ppl.json    ──► Sélection de la meilleure config GPTQ (grille d'expériences)
    ├── test_ppl.json          ──► Évaluation finale PPL FP16 vs GPTQ (1 seule lecture finale)
    ├── test_pass_at_1.jsonl   ──► Évaluation fonctionnelle pass@1 FP16 vs GPTQ (40 tâches)
    └── bench_prompts_30.json  ──► Benchmark charge vLLM (1 req & 30 req concurrentes)
```

**Règle méthodologique impérative :**
- Ne **jamais** utiliser `validation_ppl.json`, `test_ppl.json` ou `test_pass_at_1.jsonl` pour calibrer GPTQ.
- Ne **jamais** utiliser `test_ppl.json` ni `test_pass_at_1.jsonl` pour choisir entre plusieurs configurations de quantification : seul `validation_ppl.json` sert à arbitrer la grille. Les jeux `test_*` servent uniquement à rapporter la performance finale non biaisée du modèle retenu face à la baseline FP16.

---

## 3. Description détaillée de chaque jeu de données

### 3.1. `validation_ppl.json` — Jeu de validation de perplexité (88 textes)

Stratifié sur les **5 catégories linguistiques/techniques d'ILIACode**, avec un équilibre **50 % modules ERP inédits** (absents de `depot_entreprise/`) et **50 % ingénierie logicielle / ML / systèmes génériques** :

| Catégorie | Nb textes | Caractères | Tokens Qwen estimés | Contenu représentatif |
| :--- | ---: | ---: | ---: | :--- |
| `code` | 16 | 20 635 | 6 253 | **8 modules ERP inédits** (`paiements/virement.py`, `avoirs/credit_note.py`, `relances/calendrier.py`, `audit/journal_hmac.py`, `stock/reservation.py`, `contrats/sla.py`, `exports/fec_csv.py`, `devises/taux_change.py`) + **8 modules techniques génériques** (`CacheLRU`, `Token Bucket`, `Tri topologique de Kahn`, `Fusion d'intervalles`, `Client async retry/backoff`, `Trie`, `Validation SQL lecture seule`, `Tests pytest paramétrés`) |
| `fr` | 18 | 6 773 | 1 737 | Notes d'architecture, procédures ERP, spécifications métier et explications techniques (GPTQ, PagedAttention, PostgreSQL, logs structurés) |
| `en` | 18 | 6 230 | 1 597 | Documentation technique, revues d'architecture, bonnes pratiques Python/API/vLLM/sécurité |
| `darija_arabizi` | 18 | 4 463 | 1 653 | Échanges naturels développeurs/testeurs en darija marocaine latine (arabizi) mélangée au vocabulaire technique FR/EN |
| `darija_ar` | 18 | 3 914 | 1 957 | Échanges naturels développeurs/testeurs en darija marocaine en écriture arabe avec termes techniques |
| **Total** | **88** | **42 015** | **13 197** | **100 % disjoint de `depot_entreprise/` et de `test_ppl.json`** |

**Format JSON :**
```json
{
  "code": ["\"\"\"Module paiements/virement.py ...\"\"\"\n...", "..."],
  "fr": ["Note d'architecture — ...", "..."],
  "en": ["...", "..."],
  "darija_arabizi": ["...", "..."],
  "darija_ar": ["...", "..."]
}
```

---

### 3.2. `test_ppl.json` — Jeu de test final de perplexité (118 textes)

Construit selon le même principe de stratification sur **5 catégories**, avec des **modules ERP complètement distincts** de ceux de `validation_ppl.json` ET de `depot_entreprise/` :

| Catégorie | Nb textes | Caractères | Tokens Qwen estimés | Contenu représentatif |
| :--- | ---: | ---: | ---: | :--- |
| `code` | 22 | 28 931 | 8 767 | **11 modules ERP inédits** (`paie/bulletin.py`, `achats/bon_commande.py`, `fournisseurs/scoring.py`, `rbac/permissions.py`, `webhooks/dispatcher.py`, `archivage/retention.py`, `reporting/kpi_mensuel.py`, `planning/conges.py`, `import_csv/nettoyage.py`, `notifications/templates.py`, `migrations/schema_diff.py`) + **11 modules techniques génériques** (`Dijkstra`, `Parseur INI/ENV`, `Union-Find`, `Percentiles/latences`, `Détection Z-score`, `Circuit Breaker`, `Index TF-IDF`, `Aplatissement JSON`, `Pagination curseur base64`, `SemVer`, `Wilson & McNemar`) |
| `fr` | 24 | 9 998 | 2 564 | Cahiers des charges, règles RH/paie/conformité marocaine (CNSS, AMO, DAMANCOM, rétention fiscale), ingénierie logicielle |
| `en` | 24 | 7 716 | 1 978 | Spécifications API, fiabilité distribuée, quantification, tests et sécurité |
| `darija_arabizi` | 24 | 5 798 | 2 147 | Demandes et diagnostics réalistes en darija arabizi naturelle |
| `darija_ar` | 24 | 5 093 | 2 546 | Demandes et diagnostics réalistes en darija arabe naturelle |
| **Total** | **118** | **57 536** | **18 002** | **100 % disjoint de `depot_entreprise/` et de `validation_ppl.json`** |

---

### 3.3. `test_pass_at_1.jsonl` — Benchmark exécutable `pass@1` (40 tâches Python)

Conçu pour évaluer la **préservation réelle des capacités de génération de code** après quantification GPTQ INT4 (et pas uniquement la perplexité). Chaque tâche est **autonome** (bibliothèque standard Python uniquement, exécution en sous-processus isolé avec timeout 5 s).

**Répartition équilibrée :**
- **Par langue du prompt (4 × 10 = 40)** :
  - `fr` : **10** | `en` : **10** | `darija_arabizi` : **10** | `darija_ar` : **10**
- **Par niveau de difficulté** :
  - `facile` : **12** (30 %) | `moyen` : **20** (50 %) | `difficile` : **8** (20 %)
- **Par domaine métier / technique** :
  - `structures_algo` : **11** | `erp_facturation` : **9** | `erp_tickets` : **8** | `parsing_validation` : **7** | `securite_hygiene` : **5**

**Schéma d'une ligne JSONL :**
```json
{
  "task_id": "PASS1-FR-001",
  "langue_prompt": "fr",
  "domaine": "erp_facturation",
  "difficulte": "facile",
  "entry_point": "calculer_ttc_mad",
  "signature": "def calculer_ttc_mad(montant_ht: str, taux_tva: str = '0.20') -> str:",
  "prompt": "Écris une fonction Python `calculer_ttc_mad(...)` ...",
  "reference_solution": "from decimal import Decimal, ROUND_HALF_UP\n...",
  "tests": "assert calculer_ttc_mad('100.00') == '120.00'\n..."
}
```

**Analyse statistique recommandée ($n = 40$) :**
- Erreur standard : $\text{SE} = \sqrt{p(1-p)/n}$ (à $p = 0{,}85$, $\text{SE} \approx 5{,}6\,\%$, soit ~2,3 tâches).
- Intervalle de confiance de **Wilson à 95 %** pour chaque modèle (FP16 et GPTQ INT4).
- **Test binomial exact apparié de McNemar** sur les paires discordantes (réussi en FP16 / échoué en GPTQ vs inverse) pour statuer sur l'absence de régression significative.

---

### 3.4. `bench_prompts_30.json` — Prompts de charge serveur vLLM (30 requêtes)

Destiné à `brique2_serving/bench_30req.py` pour mesurer la latence (TTFT, ms/token, P50/P95/P99) et le débit agrégé (tokens/s) sous **1 requête séquentielle** puis **30 requêtes concurrentes** (FP16 vs GPTQ INT4).

**Répartition :**
- **Par type de demande** (aligné sur `brique1_nlp/reglages.json`) :
  - `fonction` : **10** | `explication` : **8** | `tests` : **6** | `agent_outil` : **6** (tous dotés d'un champ `schema_json` pour tester le décodage contraint `guided_json` / `response_format`)
- **Par langue** :
  - `fr` : **9** | `en` : **9** | `darija_arabizi` : **6** | `darija_ar` : **6**
- **Par longueur de prompt** :
  - `courte` : **12** | `moyenne` : **12** | `longue` : **6**

**Schéma d'un élément :**
```json
{
  "id": "B01",
  "type_demande": "fonction",
  "langue": "fr",
  "longueur": "courte",
  "prompt": "Écris une fonction Python avec Decimal qui calcule la TVA marocaine (20%) et le TTC d'une liste de prix HT."
}
```
*(Les 6 entrées `agent_outil` contiennent en plus une clé `"schema_json"` conforme JSON Schema Draft-07.)*

---

## 4. Audit de qualité & garanties vérifiées

Tous les contrôles automatisés sont consignés dans `eval_splits_manifest.json` (`version: "1.0.0"`) :

| Invariant audité | Résultat | Détail chiffré |
| :--- | :---: | :--- |
| Syntaxe Python (`ast.parse`) | **PASS** | `16/16` extraits `validation_ppl["code"]` et `22/22` extraits `test_ppl["code"]` valides |
| Disjonction exacte SHA-256 | **PASS** | `0` doublon exact entre `depot_entreprise/`, `validation_ppl`, `test_ppl`, `test_pass_at_1` et `bench_prompts_30` |
| Faible recouvrement lexical (8-grammes Jaccard < 0,15) | **PASS** | Max Jaccard : `0.0111` (dépôt vs val), `0.0114` (dépôt vs test), `0.0228` (val vs test), `0.0000` (dépôt vs `pass@1`) |
| Hygiène sécurité (secrets & OWASP) | **PASS** | `0` clé API, `0` mot de passe réel, `0` PII réelle, `0` motif OWASP dangereux |
| Qualité darija arabizi | **PASS** | `0` anomalie synthétique de type `l-client` / `l-7al` (écriture naturelle propre) |
| Validation exécutable `test_pass_at_1.jsonl` | **PASS** | `40/40 PASS` sur `reference_solution` et `0/40 PASS` sur stub vide (contrôle négatif) |

---

## 5. Politique Darija & intégration future avec la Brique 1 (`moteur_darija/`)

Conformément à l'architecture du cours NLP (Séance 9 — *Le darija entre dans le moteur*, `doda_test.json` et `lire.py`), les textes darija stockés dans ce dossier sont volontairement conservés en **darija naturelle propre** :
- **Aucune règle de normalisation spécifique à la Brique 1 n'est pré-appliquée en dur dans les JSON.** Cela évite tout couplage prématuré et permet d'utiliser ces jeux immédiatement pour le smoke test et les mesures de référence sur `Qwen/Qwen2.5-Coder-7B-Instruct`.
- **Dès que la Brique 1 livre `moteur_darija/` (vocabulaire étendu +399 fusions BPE) et `brique1_nlp/preprocess.py`**, il suffira d'appliquer `brique1_nlp.preprocess.preprocess()` **à la volée** sur les catégories `darija_arabizi` et `darija_ar` avant :
  1. la calibration GPTQ (afin que la Hessienne voie exactement les 399 nouveaux tokens canoniques comme en production),
  2. le calcul de perplexité / **bits par octet** et l'évaluation `pass@1` (afin de reproduire fidèlement le flux réel `B6 → brique1_nlp.preprocess → B2 vLLM`).
- *Note métrique* : entre `moteur_darija` FP16 et `moteur_darija` GPTQ INT4, le tokeniseur est identique (`152 064` entrées), donc la **perplexité par token** est directement comparable. Si l'on compare en outre `Qwen2.5-Coder-7B-Instruct` (`151 665`) et `moteur_darija` (`152 064`), il faudra rapporter les **bits par octet (bpb)**, indépendants du découpage BPE.

---

## 6. Exemples d'utilisation rapide

### Vérifier l'intégrité SHA-256 des fichiers
```python
import hashlib
import json
from pathlib import Path

base = Path("brique2_serving/eval_datasets_gptq")
manifest = json.loads((base / "eval_splits_manifest.json").read_text(encoding="utf-8"))

for nom, attendu in manifest["fichiers_sha256"].items():
    reel = hashlib.sha256((base / nom).read_bytes()).hexdigest()
    assert reel == attendu, f"Empreinte invalide pour {nom} : {reel} != {attendu}"
print("OK : les 4 fichiers correspondent exactement au manifeste SHA-256.")
```

### Évaluer la perplexité avec `compare_perplexity.py`
```python
from pathlib import Path
from brique2_serving.compare_perplexity import charger_corpus_evaluation

# Validation (sélection d'hyperparamètres GPTQ)
textes_val = charger_corpus_evaluation(Path("brique2_serving/eval_datasets_gptq/validation_ppl.json"))

# Test final (à n'utiliser qu'une seule fois sur FP16 vs vainqueur GPTQ)
textes_test = charger_corpus_evaluation(Path("brique2_serving/eval_datasets_gptq/test_ppl.json"))
```

### Charger les 40 tâches `pass@1` ou les 30 prompts vLLM
```python
import json
from pathlib import Path

base = Path("brique2_serving/eval_datasets_gptq")

taches_pass1 = [
    json.loads(ligne)
    for ligne in (base / "test_pass_at_1.jsonl").read_text(encoding="utf-8").splitlines()
    if ligne.strip()
]
prompts_bench = json.loads((base / "bench_prompts_30.json").read_text(encoding="utf-8"))

print(f"Tâches pass@1 : {len(taches_pass1)} | Prompts bench vLLM : {len(prompts_bench)}")
```
