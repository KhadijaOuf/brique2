# Documentation technique — ILIACode, Brique 2

Cette documentation décrit les fichiers présents dans le dépôt et le comportement du code tel qu’il est actuellement écrit. Elle couvre les fonctions Python, leurs étapes internes, les formats de données et les notebooks. Les commandes d’entraînement/quantification sur GPU ne sont pas exécutées ici.

## 1. Objectif et flux général

La Brique 2 prépare des textes de calibration, quantifie manuellement un modèle avec GPTQ, mesure la perplexité et la mémoire avant/après compression, puis expose le modèle avec vLLM. Un client Python et un benchmark de charge complètent le parcours.

```text
Corpus (B3 ou textes passés en paramètre)
        │
        ▼
calibration_data.py ── nettoyage, découpage, dédoublonnage, sélection
        │
        ▼
quantize_gptq.py ───── quantification GPTQ et expériences de balayage
        │                        │
        │                        └── compare_perplexity.py : qualité / VRAM / disque
        ▼
checkpoint GPTQ ──► launch_vllm.ipynb ──► client_vllm.py ──► bench_30req.py
```

Le dépôt observé contient le modèle de départ `Qwen/Qwen2.5-Coder-7B-Instruct`; le corpus métier et le modèle adapté de la Brique 1 sont des entrées futures. La quantification effective est configurée en 4 bits. Les fonctions de la Brique 2 n’implémentent pas pass@k : l’évaluation de qualité est principalement la perplexité.

## 2. Fichiers racine et configuration partagée

### `shared/config.py`

Charge `.env` lorsque `python-dotenv` existe, puis expose les chemins et secrets partagés.

| Élément | Fonctionnement |
|---|---|
| `_get_secret(key, default)` | Lit d’abord `os.environ`; sinon tente `kaggle_secrets.UserSecretsClient().get_secret`. Si Kaggle Secrets ne peut pas être importé ou interrogé, renvoie `default`. |
| `IS_KAGGLE` | Vrai si `/kaggle/working` existe. |
| `BASE_DIR` | Racine du projet calculée depuis `shared/config.py`. |
| `DEPOT_DIR` | Chemin de données B3, surchargeable avec `ILIACODE_DEPOT_DIR`. |
| `REGLAGES_PATH` | Chemin vers `brique1_nlp/reglages.json`, surchargeable avec `ILIACODE_REGLAGES_PATH`. |
| `BRIQUE2_CONFIG_PATH` | Chemin de `brique2_serving/config_brique2.json`. |
| `ACL_POLICY_PATH`, `LOGS_DIR`, `SESSIONS_DIR`, `RESULTS_*` | Chemins prévus pour les briques 3, 5 et 6; ces briques ne sont pas dans ce dépôt. |
| `WORK_DIR`, `TMP_DIR` | Sur Kaggle utilisent `/kaggle/working` et `/kaggle/tmp`; localement utilisent `brique2_serving/outputs` et `tmp_experiments`. |
| `CLE_ILIACODE`, `URL_COLAB_VLLM`, `HF_TOKEN` | Valeurs chargées via `_get_secret`. |
| `USE_MOCKS` | Booléen activé par `1`, `true` ou `yes`. |

### `brique1_nlp/reglages.json`

Réglages de génération par tâche : `fonction`, `tests`, `explication`, `agent_outil`; chaque profil fournit température, `top_p` et nombre maximal de tokens. `client_vllm.charger_reglages` lit ce fichier et conserve des valeurs par défaut si une entrée manque.

### `brique2_serving/config_brique2.json`

Configuration déclarative des paramètres modèle, calibration, GPTQ, perplexité, vLLM et benchmark. Elle contient notamment les tailles de calibration `[128, 192, 256]`, les `group_size` `[-1, 256, 128, 64, 32]`, les seuils de sélection (dégradation PPL maximale et VRAM) et les options du serveur. Toutes les constantes de ce JSON ne sont pas automatiquement consommées partout : plusieurs fonctions ont leurs propres paramètres par défaut.

### `.env.example`

Exemple de variables locales : clé API, URL vLLM, token HF, chemins optionnels et `USE_MOCKS`. Les valeurs affichées sont des exemples à remplacer; le fichier réel `.env` est ignoré par Git.

### `.gitignore`

Ignore les caches Python, `.venv`, `.env`, poids de modèles (`.safetensors`, `.bin`, etc.), dossiers de modèles et sorties GPU, ainsi que le binaire `cloudflared`.

### `requirements_kaggle.txt`

Déclare les dépendances Python pour le flux Kaggle : Transformers, Accelerate, PEFT, Datasets, GPTQModel, vLLM, httpx, dotenv, scipy, tqdm, pytest et huggingface-hub. Le commentaire suppose que PyTorch/CUDA sont déjà disponibles sur Kaggle.

## 3. Préparation de calibration — `brique2_serving/calibration_data.py`

Le résultat principal est une liste de textes ou d’objets tokenisés. Pour chaque extrait conservé, les fonctions de collecte conservent aussi des métadonnées (`id`, `source`, `categorie`, `nb_secrets_masques`). Les tailles par défaut sont `128`, `192`, `256`.

### Constantes et types

- `DEFAULT_EXTENSIONS` : `.py`, `.md`, `.txt`, `.json`, `.jsonl`.
- `DEFAULT_EXCLUDED_DIRS` : `deploiement`, `.git`, caches, environnements virtuels, `node_modules`, `data_index`, etc.
- `_FALLBACK_SECRET_PATTERNS` : motifs de secours pour clés privées, jetons usuels, AWS access key, Bearer et champs tels que `api_key`/`password`.
- `SanitizerFn` : fonction qui reçoit un texte et retourne `(texte_nettoye, nombre_masques)`.
- `SourceType` : chemin ou séquence de textes.

### Fonctions

#### `charger_config_brique2(config_path=None)`
1. Choisit `config_path` si fourni, sinon le chemin partagé `BRIQUE2_CONFIG_PATH`.
2. Si le fichier n’existe pas, retourne `{}`.
3. Sinon lit UTF-8 et parse le JSON; une erreur JSON remonte à l’appelant.

#### `_fallback_masquer_secrets(texte)`
1. Copie le texte dans `resultat` et initialise le compteur à zéro.
2. Applique chaque regex dans l’ordre.
3. Remplace la valeur secrète par `[SECRET_MASQUE]`, en gardant certains préfixes/champs capturés par les regex.
4. Additionne le nombre de remplacements et renvoie `(resultat, total)`.

Extrait représentatif :

```python
for pattern in _FALLBACK_SECRET_PATTERNS:
    resultat, n = pattern.subn("[SECRET_MASQUE]", resultat)
    total += n
```

Les motifs ayant des groupes de capture utilisent des variantes de remplacement pour préserver ces groupes.

#### `obtenir_fonction_hygiene(sanitizer=None)`
1. Renvoie immédiatement le sanitizer fourni par l’appelant, s’il y en a un.
2. Sinon tente d’importer `brique5_sec_eval.hygiene.masquer_secrets`.
3. Si l’import échoue ou n’est pas appelable, journalise un avertissement et renvoie `_fallback_masquer_secrets`.

#### `nettoyer_secrets(texte, sanitizer=None)`
Récupère la fonction d’hygiène avec `obtenir_fonction_hygiene`, puis lui passe le texte. Le retour conserve le format `(texte nettoyé, nombre masqué)`.

#### `_inferer_categorie(chemin)`
1. `.py` devient `code`.
2. Chemin contenant `ticket` ou `darija`, ou extension `.json`/`.jsonl`, devient `tickets`.
3. Le reste devient `docs`.

Cette catégorie est ensuite utilisée par l’alternance stratifiée.

#### `_decouper_texte_fenetre(texte, max_chars=3200, overlap_chars=256, min_chars=64)`
1. Retire les espaces autour du texte; renvoie `[]` s’il est sous `min_chars`.
2. Si le texte tient dans `max_chars`, renvoie un seul segment.
3. Sinon parcourt les lignes avec fins de ligne conservées et accumule un tampon jusqu’à la limite.
4. À chaque coupe, ajoute le segment puis reprend les derniers `overlap_chars` avant la ligne suivante.
5. Ajoute le tampon final s’il est assez long.
6. Cas d’une très longue ligne sans retours : découpe par tranches de pas `max_chars-overlap_chars`.

L’overlap évite de couper trop brutalement à chaque frontière, mais peut créer des recouvrements partiels qui seront ensuite dédoublonnés seulement s’ils sont identiques.

#### `_extraire_textes_fichier(chemin)`
1. Lit le fichier en UTF-8 avec remplacement des octets invalides; vide → `[]`.
2. Pour `.jsonl`, traite chaque ligne indépendamment : JSON string → texte; dictionnaire → priorité à `text`, puis `content`, puis `messages`; sinon sérialise le dictionnaire. Une ligne non JSON est gardée telle quelle.
3. Pour `.json`, parse le document; si c’est une liste, chaque chaîne est gardée et chaque autre élément sérialisé. Si parsing impossible ou forme différente, le contenu brut entier est retourné.
4. Pour les autres extensions, retourne le contenu comme texte unique.

#### `collecter_extraits_depot(...)`
1. Convertit `depot_dir` en `Path`; si absent, lève `FileNotFoundError` avec une explication.
2. Normalise les extensions et noms de dossiers exclus.
3. Si la source est un dossier, trouve récursivement les fichiers à extension autorisée et ignore ceux situés sous un répertoire exclu. Si c’est un fichier, le traite directement.
4. Pour chaque fichier, infère sa catégorie, extrait les textes puis les découpe.
5. Applique le sanitizer si `masquer_secrets_actif=True`.
6. Ignore les résultats devenus trop courts; calcule un SHA-256 tronqué à 16 caractères; ignore les empreintes déjà vues.
7. Produit des dictionnaires avec identifiant, chemin relatif/source, catégorie, texte nettoyé et nombre de secrets masqués.

Schéma d’un résultat :

```python
{
    "id": "code_0000_ab12cd",
    "source": "src/module.py",
    "categorie": "code",
    "texte": "...",
    "nb_secrets_masques": 0,
}
```

#### `collecter_extraits_depuis_textes(textes, ...)`
Même principe de découpage, nettoyage et hash que `collecter_extraits_depot`, mais prend une liste déjà en mémoire. Les éléments non chaînes sont ignorés et la catégorie est `mixte`.

#### `_augmenter_par_sous_decoupage(extraits, cible, min_chars=64)`
1. Si la quantité suffit déjà ou si la liste est vide, renvoie sans changement.
2. Initialise les empreintes déjà présentes.
3. Essaie des fenêtres de 1600, 900, 500 puis 280 caractères, avec recouvrement d’un quart de fenêtre.
4. Découpe les textes existants plus finement et ajoute seulement les nouveaux segments dont l’empreinte n’existe pas.
5. Arrête dès que `cible` est atteinte ou que les tentatives sont épuisées.

#### `ordonner_extraits_stratifies(extraits, seed=42)`
1. Regroupe les dictionnaires selon leur catégorie.
2. Trie les noms de catégories (ordre stable), puis mélange chaque groupe avec `random.Random(seed)`.
3. Prend un élément de chaque catégorie à tour de rôle jusqu’à épuisement.

Extrait simplifié :

```python
while progression:
    for categorie in cles:
        if index_par_cle[categorie] < len(groupes[categorie]):
            ordonnes.append(groupes[categorie][index_par_cle[categorie]])
            index_par_cle[categorie] += 1
```

Ce n’est pas un quota strict. Tant que chaque catégorie a des éléments, le début est équilibré à une unité près; une catégorie épuisée ne bloque pas les autres.

#### `formater_pour_gptq(textes, tokenizer=None, max_seq_len=1024, format_sortie="auto")`
1. `auto` choisit `tokenized` si un tokenizer est présent, sinon `text`.
2. Mode `text`: sans tokenizer, renvoie les chaînes; avec tokenizer, encode avec troncature puis redécode sans tokens spéciaux.
3. Mode `tokenized`: exige un tokenizer; encode en limitant à `max_seq_len`, demande un attention mask et conserve les séquences d’au moins 8 tokens sous forme `{input_ids, attention_mask}`.
4. Tout autre mode lève `ValueError`.

#### `preparer_donnees_calibration(source, n_samples=128, ...)`
1. Vérifie que `n_samples > 0`.
2. Selon le type de `source`, appelle la collecte depuis un chemin ou depuis une séquence de textes.
3. Lève une erreur si aucun extrait exploitable n’existe.
4. Tente d’augmenter par sous-découpage jusqu’à `n_samples`.
5. Ordonne stratifié avec la graine, prend les `n_samples` premiers textes, les formate pour GPTQ et les retourne.

Si la source est insuffisante, cette fonction peut retourner moins d’éléments que demandé après l’avertissement correspondant.

#### `construire_jeux_calibration(source, tailles=(128,192,256), ...)`
1. Convertit les tailles en entiers distincts, triés; refuse une liste vide ou des tailles non positives.
2. Collecte les extraits une seule fois, puis essaie d’en augmenter le nombre jusqu’à la plus grande taille.
3. Produit **un ordre stratifié commun**.
4. Pour chaque taille `n`, prend `textes_ordonnes[:n]`, puis formate ce préfixe.
5. Calcule des statistiques par taille et, si `save_dir` existe, écrit `calibration_n.jsonl` et `calibration_stats.json`.
6. Retourne un dictionnaire `{taille: dataset}`.

```python
textes_ordonnes = [item["texte"] for item in ordonnes]
jeux[n] = formater_pour_gptq(textes_ordonnes[:n], ...)
```

Ainsi `jeu[128]` est inclus dans `jeu[192]`, et `jeu[192]` dans `jeu[256]`. Le jeu 192 ajoute les positions 129 à 192 au jeu 128. Si le corpus n’atteint pas la taille cible même après sous-découpage, la liste retournée peut être plus courte; les JSONL/statistiques exposent le nombre obtenu.

#### `_compter_categories(items)`
Parcourt les éléments et incrémente un compteur par `categorie`, en prenant `mixte` si la clé manque. Retourne un dictionnaire de comptes.

## 4. Quantification — `brique2_serving/quantize_gptq.py`

### Constantes

- `MODEL_IN` : modèle Hugging Face de départ. Un commentaire donne le remplacement prévu par le modèle de B1.
- `GROUP_SIZES_DEFAUT=(-1,256,128,64,32)`.
- `GROUP_SIZES_VLLM_MARLIN=(-1,32,64,128)`.

### Fonctions

#### `detecter_environnement_gpu()`
1. Prépare un retour neutre (pas de CUDA, aucun GPU, dtype conseillé FP16).
2. Tente d’importer PyTorch et vérifie CUDA.
3. Parcourt les GPU; lit nom, mémoire totale et compute capability.
4. Utilise la compute capability minimale pour renseigner les indicateurs BF16/Marlin (Ampere ou plus, CC ≥ 8.0).
5. Retourne l’objet d’information. Si torch manque ou CUDA est indisponible, garde le retour neutre.

#### `libelle_group_size(group_size)`
Retourne `toute_la_ligne (-1)` pour `-1`, sinon `"N poids"`.

#### `verifier_compatibilite_vllm(group_size, bits=4, desc_act=False, sym=True)`
1. Juge la compatibilité générale vLLM vraie si bits=4 et `group_size=-1` ou multiple positif de 32.
2. Juge Marlin compatible si bits=4, symétrique, `desc_act=False` et taille de groupe dans la liste dédiée.
3. Ajoute des notes si `desc_act=True`, asymétrique ou taille non Marlin.
4. Retourne `{compatible_vllm, compatible_marlin, notes}`.

#### `estimer_taille_modele_go(group_size, bits=4, n_linear_params=6.53e9, n_embed_params=1.09e9)`
1. Autorise bits 4 ou 8 et une taille de groupe valide (`-1` ou positive).
2. Estime octets par poids à partir de `bits/8`, puis ajoute l’overhead de scale/zero-point réparti par groupe (ou par ligne pour `-1`).
3. Multiplie par le nombre de poids linéaires; ajoute les embeddings/sortie supposés en FP16.
4. Retourne la somme arrondie à deux décimales en Go décimaux.

#### `creer_config_gptq(bits=4, group_size=128, ...)`
1. Refuse tout `bits` différent de 4 : **le calcul accepte l’estimation 8 bits, mais le constructeur GPTQ, lui, impose 4 bits**.
2. Valide `group_size` : `-1` ou multiple positif de 16.
3. Tente de construire `gptqmodel.QuantizeConfig` avec bits, taille, `desc_act`, symétrie, séquentiel et damping.
4. En cas d’`ImportError`, tente l’équivalent `auto_gptq.BaseQuantizeConfig`.

#### `quantifier_modele_gptq(model_in, calibration_dataset, output_dir, ...)`
1. Refuse une calibration vide.
2. Crée le dossier de sortie et choisit le token HF passé en paramètre ou celui de la config commune.
3. Libère CUDA, réinitialise le pic VRAM et crée la config GPTQ.
4. Évalue les indicateurs de compatibilité vLLM/Marlin et démarre un chronomètre.
5. Charge le tokenizer du modèle source.
6. Tente GPTQModel : charge le modèle, appelle `quantize(list(calibration_dataset), batch_size)`, sauvegarde modèle et tokenizer.
7. Si GPTQModel n’est pas importable, tente AutoGPTQ avec un flux similaire.
8. Mesure durée, VRAM et taille disque; assemble les métadonnées dont paramètres, calibration, compatibilité et taille théorique.
9. Écrit `iliacode_gptq_meta.json`, supprime la référence Python au modèle, libère CUDA puis retourne les métadonnées.

```python
model = GPTQModel.load(model_in, quantize_config=quant_config, ...)
model.quantize(list(calibration_dataset), batch_size=batch_size)
model.save(str(out_path))
```

#### `selectionner_group_size_optimal(resultats, ...)`
1. Refuse une liste vide.
2. Pour chaque candidat, estime l’empreinte en choisissant la première valeur positive parmi VRAM, disque et taille théorique; sinon estime d’après `group_size`.
3. Si exigé, filtre aux candidats jugés compatibles vLLM, mais ne remplace la liste que si au moins un candidat est compatible.
4. Forme les candidats éligibles selon `delta_ppl_pct <= seuil` et taille mémoire <= seuil; si aucun ne passe, conserve les candidats disponibles.
5. Calcule un score `delta PPL + poids_memoire × surcoût mémoire + pénalité Marlin` et choisit le minimum.
6. Retourne le choix, le booléen de respect des seuils, une justification, le résultat et le classement.

#### `explorer_tailles_calibration(model_in, calibration_datasets, eval_source, ...)`
1. Crée un répertoire temporaire.
2. Évalue FP16 si la référence n’est pas fournie.
3. Pour chaque taille de calibration triée : quantifie avec `group_size` fixe, évalue le checkpoint GPTQ, fusionne les métadonnées et résultats.
4. Supprime le checkpoint temporaire si `cleanup_models=True`.
5. Compare les résultats à FP16 et identifie la taille donnant la plus faible perplexité.

#### `explorer_group_sizes(model_in, calibration_dataset, eval_source, ...)`
Même structure de boucle, mais la calibration reste fixe et le `group_size` varie. Après comparaison avec FP16, appelle `selectionner_group_size_optimal` avec les seuils et ajoute `decision_optimale` au résultat.

#### `executer_pipeline_complet_gptq(...)`
1. Charge le tokenizer et construit les jeux calibrés imbriqués; sauvegarde les splits sous `rapports_dir/calibration_splits`.
2. Calcule la référence FP16.
3. Phase A : mesure les tailles de calibration avec un `group_size` fixe; récupère `n_calib_opt` selon PPL minimale.
4. Phase B : teste les `group_sizes` avec ce jeu de calibration; récupère `gs_opt` selon la décision composite.
5. Phase C : quantifie une dernière fois dans le répertoire final et évalue le checkpoint final relu.
6. Fusionne les résultats des expériences et données GPU dans la synthèse.
7. Écrit `rapport_perplexite_gptq.json` et `.md`, retourne la synthèse.

#### `_cli()` et point d’entrée
Déclare les options `--model-in`, `--depot-dir`, `--eval-source`, `--output-dir`, `--mode`, tailles, groupe et longueur de séquence. `single` prépare et quantifie un modèle; `sweep-calib` compare les tailles de calibration; `sweep-group` compare les groupes; `full` appelle le pipeline complet. Le bloc `if __name__ == "__main__"` configure le logging puis lance `_cli`.

## 5. Évaluation — `brique2_serving/compare_perplexity.py`

#### `liberer_memoire_gpu()`
Force `gc.collect`; si PyTorch/CUDA existent, synchronise CUDA, vide le cache et tente `ipc_collect`. L’absence de torch est tolérée.

#### `mesurer_vram_go()`
Sans CUDA renvoie des zéros. Sinon somme `memory_allocated` et `max_memory_allocated` de tous les GPU et retourne allocation courante, pic et nombre de GPU.

#### `reinitialiser_pic_vram()`
Appelle `reset_peak_memory_stats` sur chaque GPU CUDA disponible.

#### `mesurer_taille_disque_go(model_dir)`
Renvoie zéro si le chemin n’existe pas; mesure directement un fichier; pour un dossier, somme d’abord les fichiers de poids connus (`safetensors`, `bin`, `pt`, `pth`), sinon tous les fichiers. Unité Go décimale.

#### `charger_corpus_evaluation(eval_source, masquer_secrets_actif=True)`
1. Dictionnaire → conserve les chaînes non vides par catégorie.
2. Chemin JSON → parse dictionnaire ou liste (`texte`/`text` pour objets).
3. Autre chemin/fichier/dossier → s’appuie sur `collecter_extraits_depot`, puis regroupe par catégorie.
4. Séquence → garde les chaînes non vides sous catégorie `global`.
5. Lève une erreur si la source manque ou reste vide.

#### `_obtenir_device_entree(model, device=None)`
Utilise le `device` fourni; sinon inspecte `hf_device_map` pour trouver d’abord un module d’embedding sur GPU, puis un périphérique non CPU/disque. En dernier recours prend le device du premier paramètre ou choisit CUDA/CPU.

#### `calculer_perplexite_sur_textes(model, tokenizer, textes, max_length=2048, stride=512, device=None)`
1. Valide que les textes existent et que `0 < stride <= max_length`.
2. Passe le modèle en mode eval; détermine le périphérique d’entrée.
3. Joint les textes avec EOS (ou double saut de ligne), tokenise sans ajout de tokens spéciaux.
4. Parcourt les tokens par fenêtres de longueur maximale `max_length`, avançant de `stride`.
5. Masque avec `-100` les tokens de contexte déjà comptés; transmet `input_ids` et `labels` au modèle.
6. Pondère chaque loss par le nombre de labels réellement évalués, accumule en Python float puis calcule `exp(loss_moyenne)`.
7. Retourne PPL, NLL moyenne, nombre de tokens et textes et durée.

#### `evaluer_modele_sur_corpus(model, tokenizer, eval_corpus, ...)`
Évalue chaque catégorie séparément lorsque plusieurs catégories existent; concatène les textes et calcule aussi une mesure globale. Retourne `{global, par_categorie}`.

#### `evaluer_modele_fp16(model_in, eval_source, ...)`
Charge le corpus, libère la VRAM et réinitialise le pic; charge tokenizer et modèle causal en FP16 avec `device_map`; mesure la VRAM après chargement; calcule les PPL; rassemble format, modèle, temps, mémoire et taille disque si le modèle est un chemin local; supprime le modèle et nettoie CUDA.

#### `evaluer_modele_gptq(model_gptq_dir, eval_source, ...)`
Charge tokenizer; tente `GPTQModel.load`; en cas d’exception, bascule vers `AutoModelForCausalLM.from_pretrained`. Calcule les mêmes champs de résultat que l’évaluation FP16, en ajoutant taille de groupe et taille de calibration; libère ensuite le modèle.

#### `_verdict_perplexite(delta_pct)`
Mappe ≤1 % sur `EXCELLENT`, ≤2 % `BON`, ≤5 % `ACCEPTABLE`, sinon `DEGRADE`.

#### `comparer_resultats(ref_fp16, resultats_gptq)`
Valide la PPL FP16 positive; pour chaque modèle GPTQ calcule différence absolue/relative de PPL, gain/ratio VRAM si les mesures sont positives et verdict. Retourne référence et candidats annotés. C’est une fonction Python pure sans GPU.

#### `generer_rapport_markdown(comparaison, output_md_path=None)`
Construit un tableau Markdown avec référence FP16 et chaque candidat GPTQ; écrit le fichier si le chemin est fourni; retourne aussi le texte.

#### `sauvegarder_rapport_json(comparaison, output_json_path)`
Crée le dossier parent, écrit le JSON indenté UTF-8 et retourne le chemin.

## 6. Client — `brique2_serving/client_vllm.py`

Le fichier présent utilise actuellement `response_format` avec `json_schema` pour les sorties structurées. L’entête historique mentionne encore `guided_json`; le code exécuté construit bien `response_format`.

#### Exceptions `VLLMAuthError` et `VLLMRequestError`
Sous-classes de `PermissionError` et `RuntimeError`; distinguent HTTP 401 des erreurs serveur/réponses invalides.

#### `charger_reglages(reglages_path=None)`
1. Copie les profils de `REGLAGES_DEFAUT` pour ne pas modifier la constante.
2. Lit le chemin fourni ou le chemin partagé.
3. Si JSON dictionnaire valide, fusionne les entrées connues qui ont une température.
4. En cas de fichier absent, erreur de lecture ou JSON mal formé, garde les valeurs par défaut.

#### `formulaire(messages, type_demande="explication", schema_json=None, ..., schema_name="iliacode_schema")`
1. Refuse une liste de messages vide.
2. Charge les réglages et refuse une catégorie inconnue.
3. Construit le payload `model`, messages copiés, température, `top_p`, max tokens et flag `stream`.
4. Si un schéma est fourni, ajoute :

```python
payload["response_format"] = {
    "type": "json_schema",
    "json_schema": {"name": schema_name, "schema": schema_json},
}
```

#### `_construire_headers(api_key)`
Retourne `Content-Type: application/json`; ajoute `Authorization: Bearer ...` uniquement si une clé non vide est fournie.

#### `_normaliser_url_chat(url_vllm)`
Retire les slashs finaux. Retourne inchangé si l’URL finit déjà par `/chat/completions`; ajoute `/chat/completions` à une base `/v1`; sinon ajoute `/v1/chat/completions`.

#### `_streamer_sse(endpoint, payload, headers, timeout, client=None)`
1. Réutilise le client HTTP fourni ou crée son propre client.
2. Ouvre un POST en streaming; traite HTTP 401 comme `VLLMAuthError`, autres statuts ≥400 comme `VLLMRequestError`.
3. Parcourt les lignes `data:`; ignore lignes vides/étrangères et JSON invalide.
4. Arrête à `[DONE]`; extrait `choices[0].delta.content` et le yield.
5. Ferme uniquement le client qu’elle a créé elle-même.

#### `demander(messages, ..., stream=False, ...)`
1. Choisit URL et clé explicites ou celles de `shared.config`.
2. Normalise l’endpoint, crée le payload via `formulaire`, puis les headers.
3. Streaming → retourne l’itérateur `_streamer_sse`.
4. Sinon envoie un POST, ferme le client possédé, convertit 401 et HTTP ≥400 en exceptions dédiées.
5. Parse le JSON; exige `choices`; renvoie le contenu du premier message assistant sous forme de chaîne.

#### `verifier_sante_vllm(url_vllm=None, api_key=None, timeout=10)`
Construit `/v1/models`, envoie GET authentifié, lève `VLLMAuthError` sur 401 et les erreurs HTTP via `raise_for_status`, sinon retourne le JSON.

#### `verifier_refus_sans_cle(url_vllm=None, timeout=10)`
Appelle le même endpoint sans header Authorization; retourne vrai uniquement si le statut reçu est 401.

## 7. Benchmark — `brique2_serving/bench_30req.py`

#### `_envoyer_une_requete(client, endpoint, headers, prompt, type_demande, model, max_tokens)`
1. Construit une requête avec `formulaire` et un seul message utilisateur.
2. Chronomètre le POST asynchrone.
3. Statut autre que 200 → retourne un résultat d’échec avec extrait de réponse.
4. Succès → lit `usage` pour les tokens; si le serveur ne donne pas de completion tokens, estime par nombre de mots générés.
5. Calcule ms/token et tokens/s; capture les exceptions dans une structure d’échec.

#### `_agreger_lot(resultats, duree_murale_sec)`
Filtre les réussites, somme tokens, calcule débit total sur durée murale, moyenne débit individuel, moyenne ms/token, médiane durée et p95 approximatif. Retourne aussi comptes succès/échec.

#### `executer_benchmark_async(prompts, ..., nb_paralleles=30, ...)`
1. Refuse une liste de prompts vide.
2. Résout URL, endpoint, clé et nom de modèle.
3. Crée un `httpx.AsyncClient` avec limites adaptées.
4. Phase B=1 : envoie `prompts[0]` seul et agrège.
5. Phase parallèle : répète les prompts en rotation jusqu’à `nb_paralleles`, lance les tâches avec `asyncio.gather`, agrège.
6. Retourne étiquette, endpoint, modèle, limite tokens, stats B=1 et lot.

#### `lancer_benchmark(prompts, **kwargs)`
Wrapper synchrone: appelle `asyncio.run(executer_benchmark_async(...))`.

#### `comparer_benchmarks(bench_fp16, bench_gptq, output_md_path=None)`
Extrait stats single/batch; calcule le gain de débit total GPTQ/FP16 si le débit FP16 est non nul; construit un tableau Markdown de latence, débit et succès; sauvegarde facultativement puis retourne le Markdown.

#### `_charger_prompts_fichier(chemin)`
Lit UTF-8; JSON liste → chaînes conservées ou champ `prompt` puis `question` des objets; sinon découpe les lignes non vides.

#### `_cli()`
Expose `--prompts-file`, nombre parallèle, tokens, étiquette, modèle, URL, chemin JSON de sortie; charge les prompts, exécute le benchmark, affiche JSON et sauvegarde si demandé. Le bloc `__main__` l’appelle.

## 8. Tests — organisation par responsabilité

Les tests sont séparés afin que `test_client_vllm.py` ne contienne que le client HTTP. Chaque fonction de test possède une docstring expliquant son intention.

### `brique2_serving/tests/test_client_vllm.py`

Ce fichier contient cinq tests du client. `_creer_mock_client` est un auxiliaire et non un test : il simule un endpoint HTTP qui vérifie le header Bearer, puis renvoie du JSON ou des événements SSE.

| Test | Vérification |
|---|---|
| `test_lecture_reglages_json_quatre_types` | Les quatre réglages de tâche sont chargés depuis un JSON temporaire et les valeurs sont fusionnées correctement. |
| `test_formulaire_format_et_guided_json` | Le payload standard contient messages et paramètres attendus; le schéma JSON est représenté avec `response_format` et `json_schema`. Le nom conserve la terminologie historique `guided_json`. |
| `test_formulaire_type_demande_inconnu` | Une demande avec un type absent de la configuration lève `ValueError`. |
| `test_demander_refus_401_sans_cle` | Une réponse 401 simulée est transformée en `VLLMAuthError`. |
| `test_demander_authentifie_normal_et_streaming` | Un appel authentifié retourne le texte complet; un appel SSE produit les fragments attendus. |

Ces tests utilisent `httpx.MockTransport`; ils ne lancent pas de vrai serveur vLLM.

### `brique2_serving/tests/test_calibration_data.py`

Les dix tests couvrent le masquage de secrets (cas simple, dix formats, idempotence), la normalisation Darija/Arabizi, le filtre d’injection, le scraping factice multi-langues, la disjonction hold-out/calibration, l’inclusion des tailles, le filtrage tokenisé, l’intégrité des splits figés (SHA-256), leur auto-détection et le hook de prétraitement B1.

### `brique2_serving/tests/test_quantize_gptq.py`

- `test_estimation_taille_modele_selon_group_size` : contrôle l’ordre des estimations mémoire selon `group_size` et une plage pour gs=128.
- `test_comparaison_perplexite_et_selection_group_size_optimal` : utilise des mesures fictives pour vérifier les deltas PPL, verdicts, sélection de groupe et rapport.

Ces tests n’exécutent pas GPTQ sur GPU.

### `brique2_serving/tests/test_project_integrity.py`

- `test_fichiers_config_et_notebooks_valides` : contrôle des valeurs de configuration et la validité/version/nombre minimal de cellules des notebooks ciblés.
- `test_config_brique2_et_syntaxe_notebook_experiments` : vérifie les chemins de splits/corpus dans la configuration puis parse la syntaxe Python des cellules de l’expérience.

### Autres fichiers de tests déjà séparés

- `test_eval_pass_at_1.py` : isolation de l’extraction/exécution de code avec timeout et tests statistiques pass@k/McNemar.
- `test_smart27_runner.py` : répartition SMART27, sélection interne/fusion de rapport et syntaxe de notebooks correspondants.
- `test_smoke_test_gptq.py` : splits disjoints, grille smoke/full, reprise incrémentale, estimations Kaggle et notebook de smoke test.
- `tests/__init__.py` : marque le dossier comme package Python.

Lancer tous les tests du dossier avec `pytest brique2_serving/tests/ -v`. Les tests de logique avec mocks/données synthétiques ne remplacent pas une expérience réelle du modèle sur GPU.

## 9. Notebooks

### `brique2_serving/kaggle_gptq_experiments.ipynb`

Notebook d’expérience de quantification : (1) vérifie GPU et installe dépendances; (2) ajoute le dépôt Python et récupère secrets; (3) définit modèle, dépôt calibration et corpus d’évaluation; (4) prépare les jeux imbriqués; (5) mesure référence FP16; (6) balaie calibration 128/192/256 avec group size fixe; (7) balaie group sizes; (8) quantifie et évalue le checkpoint final; (9) permet éventuellement de pousser le modèle vers un dépôt privé HF. Les cellules de code entraînent/chargent des modèles et requièrent GPU, accès réseau et données configurées.

### `brique2_serving/launch_vllm.ipynb`

Notebook de service : vérifie/install vLLM et cloudflared; configure secrets et choix base/GPTQ; lance vLLM en arrière-plan et attend `/health`; ouvre le tunnel; vérifie authentification, génération, JSON structuré et streaming; lance le benchmark de requêtes. La configuration du tunnel rend l’URL accessible via Cloudflare selon le mode choisi.

### `brique2_serving/notebook_colab.ipynb`

État présent : **une cellule de code uniquement**, contenant `pip install gptqmodel transformers torch datasets`. Ce notebook ne contient pas encore de pipeline d’expériences.

### Écart entre README et fichiers présents

Le README mentionne `launch_vllm_kaggle.ipynb`; ce fichier n’apparaît pas dans l’inventaire actuel. Le notebook présent `notebook_colab.ipynb` n’est pas encore décrit dans le README et se limite à installer des paquets.

## 10. Documentation textuelle et marqueurs de package

### `README_BRIQUE2_KAGGLE.md`

Guide d’installation/exécution Kaggle, liste des composants, secrets à définir, ordre d’exécution des notebooks, remplacement du modèle initial et commandes Git proposées. Certaines descriptions sont à synchroniser avec l’état courant (notamment le notebook Kaggle absent et le nouveau notebook Colab).

### `brique2_serving/choix_moteur.md`

Argumentaire du choix de Qwen2.5-Coder-7B-Instruct : contraintes GPU, licence, comparaison de modèles, mesures et hypothèses de dimensionnement. Les mentions de HumanEval/MBPP justifient le choix, mais ce fichier ne calcule pas ces scores.

### `brique2_serving/__init__.py`, `shared/__init__.py`, `brique2_serving/tests/__init__.py`

Marqueurs de packages Python; aucun traitement fonctionnel.

## 11. Sorties attendues et points de lecture

- Splits de calibration : `calibration_128.jsonl`, `calibration_192.jsonl`, `calibration_256.jsonl`, statistiques JSON.
- Modèle quantifié : dossier indiqué par `output_dir`, incluant poids, tokenizer et `iliacode_gptq_meta.json`.
- Rapport d’expériences : JSON complet et tableau Markdown.
- Mesures disponibles : perplexité, VRAM, taille disque, temps de quantification, latence et débit HTTP.
- Mesure non disponible dans le code actuel : pass@k ou autre score de réussite fonctionnelle des solutions de code générées.

