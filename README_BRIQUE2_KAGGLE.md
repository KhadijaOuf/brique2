# ILIACode — Brique 2 (`brique2_serving/`) — Mode d'Emploi Kaggle

Ce dossier contient l'ensemble des modules Python, notebooks Kaggle, fichiers de configuration et tests `pytest` de la **Brique 2 : Quantification GPTQ Manuelle & Serveur vLLM**.

> **Architecture 3 voies stricte (Anti-Data-Leakage) :** les jeux définitifs de calibration GPTQ (`128 ⊂ 192 ⊂ 256`, assainis sans secrets ni `deploiement/`) sont figés et vérifiés SHA-256 dans `brique2_serving/calibration_datasets_gptq/`, tandis que la validation (`validation_ppl.json`), le test final (`test_ppl.json`, `test_pass_at_1.jsonl`) et le benchmark vLLM (`bench_prompts_30.json`) sont fournis séparément dans `brique2_serving/eval_datasets_gptq/` avec **0 chevauchement SHA-256**. Toutes les fonctions restent paramétrées (`depot_dir`, `source`, `eval_source`) pour permettre une régénération complète depuis `depot_entreprise/` si besoin.

---

## 1. Contenu livré dans le dossier `brique 2`

| Fichier | Rôle (Guide Brique 2) |
| :--- | :--- |
| `brique2_serving/calibration_data.py` | Pipeline paramétré de calibration GPTQ (`128 ⊂ 192 ⊂ 256`), chargeur de splits figés avec contrôle SHA-256 + anti-fuite, hook `preprocess_fn` (B1), exclusion de `deploiement/`, masquage idempotent des secrets (B5) et CLI `--export`/`--verify`. |
| `brique2_serving/calibration_datasets_gptq/` | Splits définitifs figés (`calibration_128.jsonl`, `calibration_192.jsonl`, `calibration_256.jsonl`), manifeste SHA-256 (`calibration_splits_manifest.json`) et documentation complète (`README.md`). |
| `brique2_serving/eval_datasets_gptq/` | Jeux indépendants d'évaluation (`validation_ppl.json`, `test_ppl.json`, `test_pass_at_1.jsonl`, `bench_prompts_30.json`) + manifeste SHA-256 (0 chevauchement avec la calibration). |
| `brique2_serving/quantize_gptq.py` | Quantification **INT4 manuelle par GPTQ** (`gptqmodel`), balayage **`128 / 192 / 256`** + balayage **`group_size`** (`-1` toute la ligne, `256`, `128`, `64`, `32`), sélection automatique du `group_size` optimal, **Swap en 1 ligne** (`MODEL_IN`). |
| `brique2_serving/compare_perplexity.py` | Calcul exact de la perplexité (fenêtre glissante strided), empreinte VRAM & disque **avant (FP16)** vs **après (GPTQ INT4)**, export JSON & tableau Markdown. |
| `brique2_serving/kaggle_gptq_experiments.ipynb` | Notebook **Kaggle GPU T4 x2** exécutant tout le protocole expérimental (FP16 → 128/192/256 → `group_size` optimal → sauvegarde `moteur_darija_gptq/`). |
| `brique2_serving/launch_vllm.ipynb` | Notebook **Google Colab GPU L4** (nom conventionnel officiel — ticket `#14 [B2.04]`) lançant `vllm serve` (`--quantization gptq`, `--enable-lora`, `--api-key "$CLE_ILIACODE"`, `--block-size 16`, `--max-num-seqs 32`, `--enable-prefix-caching`) + tunnel `cloudflared` + tests 401/200/`guided_json`/SSE. |
| `brique2_serving/launch_vllm_kaggle.ipynb` | Variante **Kaggle GPU T4 x2** (gratuite) pour tester et valider le serveur vLLM avant déploiement sur Colab L4. |
| `brique2_serving/client_vllm.py` | SDK client unique (`formulaire()`, `demander()`) importé par B4 et B6 (lecture `reglages.json`, `Bearer $CLE_ILIACODE`, `guided_json`, streaming SSE). |
| `brique2_serving/bench_30req.py` | Benchmark asynchrone (`asyncio`/`httpx`) sur **1 puis 30 requêtes simultanées** (ms/token, tokens/s, comparaison FP16 vs GPTQ INT4). |
| `brique2_serving/choix_moteur.md` | Justification complète en 7 étapes (GenAI S1/S2/S3) de `Qwen2.5-Coder-7B-Instruct` et du dimensionnement mémoire. |
| `brique2_serving/config_brique2.json` | Fichier de configuration centralisé (paramètres Kaggle, grille `128/192/256`, `group_sizes`, options vLLM). |
| `brique2_serving/tests/test_client_vllm.py` | Tests `pytest` vérifiant `formulaire()`, `reglages.json`, refus HTTP 401, streaming, `calibration_data`, sélection du `group_size` optimal et comparaison perplexité. |
| `shared/config.py`, `brique1_nlp/reglages.json`, `requirements_kaggle.txt`, `.env.example`, `.gitignore` | Configuration partagée compatible PC local & Kaggle Secrets. |

---

## 2. Exécution sur Kaggle (Recommandation : `GPU T4 x2` + `Internet ON`)

1. **Secrets Kaggle** (`Add-ons → Secrets`) : ajouter `CLE_ILIACODE` (et `HF_TOKEN` si vous utilisez un dépôt Hugging Face privé pour `moteur_darija/`).
2. **Splits calibration & évaluation prêts à l'emploi** : `brique2_serving/calibration_datasets_gptq/` (`128 ⊂ 192 ⊂ 256`) et `brique2_serving/eval_datasets_gptq/` (`validation_ppl.json`, `test_ppl.json`) sont déjà versionnés et vérifiés SHA-256 dans le dépôt (pas besoin de monter `depot_entreprise/` sauf pour régénérer).
3. **Lancer `kaggle_gptq_experiments.ipynb`** :
   - Les chemins par défaut pointent directement vers `brique2_serving/calibration_datasets_gptq/` (calibration) et `brique2_serving/eval_datasets_gptq/validation_ppl.json` (validation séparée).
   - Exécuter toutes les cellules : le notebook vérifie les empreintes SHA-256 et la disjonction anti-fuite, compare FP16 vs GPTQ INT4 sur `128 / 192 / 256` puis sur `group_size ∈ {-1, 256, 128, 64, 32}`, nettoie `/kaggle/tmp` entre chaque run (pour respecter la limite 20 Go de `/kaggle/working`), et sauvegarde uniquement le modèle optimal dans `/kaggle/working/moteur_darija_gptq/`.
4. **Lancer `launch_vllm.ipynb`** :
   - Jour 1 (avant B1) : laisser `MODE_GPTQ_FINAL = False` (sert `Qwen/Qwen2.5-Coder-7B-Instruct` en TP=2 sur T4 x2 pour débloquer B4/B5/B6).
   - Après B1 + 2.1 : passer `MODE_GPTQ_FINAL = True` → sert `moteur_darija_gptq/` + `lora_iliacode/` et affiche l'URL `https://xxxx.trycloudflare.com/v1` à mettre dans `.env`.

---

## 3. Le Swap en 1 ligne (quand B1 livre `moteur_darija/`)

Dans `brique2_serving/quantize_gptq.py` (et dans la cellule 3 de `kaggle_gptq_experiments.ipynb`) :
```python
# AVANT :
MODEL_IN = "Qwen/Qwen2.5-Coder-7B-Instruct"
# APRES (1 seule ligne changee) :
MODEL_IN = "votre-user/iliacode-moteur-darija"
```

---

## 4. Vérification locale & commandes Git

```bash
pytest brique2_serving/tests/ -v

git checkout -b brique2_serving
git add brique2_serving/*.py brique2_serving/*.md brique2_serving/*.ipynb brique2_serving/*.json brique2_serving/tests/
git commit -m "Brique 2 : GPTQ manuel (128/192/256 + group_size optimal), vLLM Kaggle + cloudflared, client et bench"
git push -u origin brique2_serving
```
