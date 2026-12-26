# Quantification GPTQ INT4 Finale — Vrai `moteur_darija/` (Ground Truth 16 bits vs E1, E2, E3, E4)

## 1. Contexte & Garanties Méthodologiques

- **Run ID** : `quantification_finale_moteur_darija_v2_complet`
- **Mise à jour (UTC)** : `2026-12-26T14:16:42.179759+00:00`
- **Ground Truth (Brique 1)** : `/content/drive/MyDrive/iliacode/moteur_darija` (`vocab_size = 152064`, `+399` tokens Darija, `15.231 Go`)
- **Prétraitement Brique 1 à la volée** : `True` (`brique1_nlp.preprocess` identique sur Ground Truth 16 bits et E1–E4)
- **Anti-fuite SHA-256** : `True` (`calibration_192.jsonl` ∩ `validation_ppl` ∩ `test_ppl` ∩ `test_pass_at_1` = ∅)
- **Décodage `pass@1`** : `temperature = 0.0` (déterministe, aligné sur `brique1_nlp/reglages.json`), `max_new_tokens = 512`, `n = 40` tâches
- **GPU** : `{'cuda_available': True, 'nb_gpus': 1, 'gpus': [{'index': 0, 'nom': 'NVIDIA L4', 'vram_go': 23.66, 'compute_capability': '8.9'}], 'vram_totale_go': 23.66, 'supports_bf16': True, 'supports_marlin': True, 'recommended_dtype': 'float16'}`
- **Stockage Drive** : **les 4 modèles quantifiés sont tous sauvegardés** dans `/content/drive/MyDrive/B2_Quantification_Finale_Moteur_Darija/modeles_quantifies`

---

## 2. Ground Truth — `moteur_darija/` Original (16 bits, non quantifié)

- **Validation (`validation_ppl.json`, 88 textes)** : PPL = **`7.8595`** | BPB = **`0.7594`** | Tokens = `11757`
- **Test gelé (`test_ppl.json`, 118 textes)** : PPL = **`8.1258`** | BPB = **`0.7949`** | Tokens = `16498`
- **Empreinte mémoire 16 bits** : Disque = **`15.231 Go`** | VRAM allouée = `15.231 Go` | Pic VRAM = `19.218 Go`
- **`pass@1` (`test_pass_at_1.jsonl`, 40 tâches)** : **`42.50%`** (`17/40`) | IC Wilson 95% = `[28.51%, 57.80%]` | SE = `±7.82%`
- **Syntaxe valide `pass@1`** : `100.0%` | Vitesse indicative : `17.05 tok/s` (`9.78 s/tâche`)
- **Typologie résultats 16 bits** : `{'OK': 17, 'NameOrImportError': 1, 'AssertionError': 12, 'RuntimeTypeValueError': 9, 'AutreErreur': 1}`

---

## 3. Tableau Maître Comparatif — Ground Truth (`moteur_darija` 16 bits) vs E1, E2, E3, E4

| Modèle / Exp | Config ID | `da` / `sym` / `gs` | PPL Val (Δ%) | PPL Test (Δ%) | BPB Test (Δ) | `pass@1` (IC 95%) | Δ `pass@1` | McNemar p | Accord (Regr/Gain) | Disque (Ratio) | VRAM pic | Score Val | Marlin |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ground Truth (16 bits)** | `moteur_darija` (original) | `—` | **7.8595** (0.00%) | **8.1258** (0.00%) | `0.7949` (0.0000) | **42.50%** (`17/40`, [28.5–57.8]) | `0.00 pt` | `REF` | `100%` (0/0) | `15.231 Go` (1.00×) | `19.218 Go` | `REF` | `—` |
| **E1** | `gptq_b4_da0_sym1_c192_gs32` | `0/1/32` | 8.0589 (+2.54%) | **8.2695** (+1.77%) | `0.8015` (+0.0066) | **45.00%** (`18/40`, [30.7–60.2]) | `+2.50 pt` | `1.0000` | `87.5%` (-2/+3) | `5.958 Go` (2.56×) | `9.84 Go` | `3.9770` | **OUI** |
| **E2** | `gptq_b4_da1_sym1_c192_gs32` | `1/1/32` | 8.0242 (+2.10%) | **8.2428** (+1.44%) | `0.8003` (+0.0054) | **42.50%** (`17/40`, [28.5–57.8]) | `+0.00 pt` | `1.0000` | `95.0%` (-1/+1) | `5.958 Go` (2.56×) | `9.85 Go` | `3.5370` | Non |
| **E3** | `gptq_b4_da0_sym0_c192_gs64` | `0/0/64` | 7.9940 (+1.71%) | **8.2320** (+1.31%) | `0.7998` (+0.0049) | **50.00%** (`20/40`, [35.2–64.8]) | `+7.50 pt` | `0.4531` | `82.5%` (-2/+5) | `5.703 Go` (2.67×) | `9.69 Go` | `2.7645` | Non |
| **E4** | `gptq_b4_da1_sym0_c192_gs32` | `1/0/32` | 7.9712 (+1.42%) | **8.2057** (+0.98%) | `0.7986` (+0.0037) | **47.50%** (`19/40`, [32.9–62.5]) | `+5.00 pt` | `0.6250` | `90.0%` (-1/+3) | `5.958 Go` (2.56×) | `9.95 Go` | `2.8570` | Non |

*(Légende : `*` sur McNemar indique une différence statistiquement significative à p < 0,05 ; `Accord (-Regr/+Gain)` indique le % de tâches au verdict identique à 16 bits, le nombre de régressions `16b OK → INT4 KO`, et le nombre de gains `16b KO → INT4 OK`.)*

---

## 4. Détail PPL & BPB Test gelé (`test_ppl.json`) par catégorie linguistique

| Modèle | `code` | `darija_ar` | `darija_arabizi` | `en` | `fr` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Ground Truth (16 bits)** | **2.1205** (bpb 0.305) | **73.5370** (bpb 1.354) | **91.6490** (bpb 2.331) | **27.7321** (bpb 0.877) | **9.4228** (bpb 0.831) |
| **E1** (`gptq_b4_da0_sym1_c192_gs32`) | 2.1380 (+0.83%) | 74.9507 (+1.92%) | 92.7733 (+1.23%) | 28.5036 (+2.78%) | 9.6166 (+2.06%) |
| **E2** (`gptq_b4_da1_sym1_c192_gs32`) | 2.1325 (+0.57%) | 74.2750 (+1.00%) | 93.5115 (+2.03%) | 29.3010 (+5.66%) | 9.5875 (+1.75%) |
| **E3** (`gptq_b4_da0_sym0_c192_gs64`) | 2.1373 (+0.79%) | 74.9338 (+1.90%) | 92.1247 (+0.52%) | 28.6283 (+3.23%) | 9.5440 (+1.29%) |
| **E4** (`gptq_b4_da1_sym0_c192_gs32`) | 2.1335 (+0.61%) | 74.0796 (+0.74%) | 93.0513 (+1.53%) | 28.3156 (+2.10%) | 9.6498 (+2.41%) |

---

## 5. Détail `pass@1` par langue, par difficulté & typologie des erreurs (`test_pass_at_1.jsonl`)

### 5.1. Ventilation par langue (`fr`, `en`, `darija_arabizi`, `darija_ar` — 10 tâches chacune)

| Modèle | Global (`n=40`) | `fr` (`n=10`) | `en` (`n=10`) | `darija_arabizi` (`n=10`) | `darija_ar` (`n=10`) | Syntaxe valide | Vitesse (`tok/s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ground Truth (16 bits)** | **42.5%** (17/40) | 30.0% (3/10) | 30.0% (3/10) | 60.0% (6/10) | 50.0% (5/10) | 100.0% | 17.1 |
| **E1** (`gptq_b4_da0_sym1_c192_gs32`) | **45.0%** (18/40) | 30.0% (3/10) | 40.0% (4/10) | 60.0% (6/10) | 50.0% (5/10) | 100.0% | 23.3 |
| **E2** (`gptq_b4_da1_sym1_c192_gs32`) | **42.5%** (17/40) | 20.0% (2/10) | 30.0% (3/10) | 70.0% (7/10) | 50.0% (5/10) | 100.0% | 22.5 |
| **E3** (`gptq_b4_da0_sym0_c192_gs64`) | **50.0%** (20/40) | 40.0% (4/10) | 30.0% (3/10) | 80.0% (8/10) | 50.0% (5/10) | 100.0% | 23.0 |
| **E4** (`gptq_b4_da1_sym0_c192_gs32`) | **47.5%** (19/40) | 20.0% (2/10) | 30.0% (3/10) | 80.0% (8/10) | 60.0% (6/10) | 100.0% | 10.3 |

### 5.2. Ventilation par difficulté & typologie des erreurs

| Modèle | `facile` (`n=12`) | `moyen` (`n=20`) | `difficile` (`n=8`) | OK | SyntaxError | AssertionError | Timeout | Autre |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ground Truth (16 bits)** | 50.0% (6/12) | 45.0% (9/20) | 25.0% (2/8) | 17 | 0 | 12 | 0 | 11 |
| **E1** (`gptq_b4_da0_sym1_c192_gs32`) | 50.0% (6/12) | 50.0% (10/20) | 25.0% (2/8) | 18 | 0 | 11 | 0 | 11 |
| **E2** (`gptq_b4_da1_sym1_c192_gs32`) | 50.0% (6/12) | 45.0% (9/20) | 25.0% (2/8) | 17 | 0 | 12 | 0 | 11 |
| **E3** (`gptq_b4_da0_sym0_c192_gs64`) | 50.0% (6/12) | 55.0% (11/20) | 37.5% (3/8) | 20 | 0 | 11 | 0 | 9 |
| **E4** (`gptq_b4_da1_sym0_c192_gs32`) | 50.0% (6/12) | 50.0% (10/20) | 37.5% (3/8) | 19 | 0 | 13 | 0 | 8 |

---

## 6. Analyse des discordances tâche par tâche (vs Ground Truth 16 bits)

| Exp | Config ID | Régressions (`16 bits OK → GPTQ KO`) | Gains (`16 bits KO → GPTQ OK`) |
| :---: | :--- | :--- | :--- |
| **E1** | `gptq_b4_da0_sym1_c192_gs32` | `PASS1-AR-038`, `PASS1-DAR-030` | `PASS1-AR-039`, `PASS1-DAR-028`, `PASS1-EN-017` |
| **E2** | `gptq_b4_da1_sym1_c192_gs32` | `PASS1-FR-008` | `PASS1-DAR-026` |
| **E3** | `gptq_b4_da0_sym0_c192_gs64` | `PASS1-EN-016`, `PASS1-EN-018` | `PASS1-DAR-026`, `PASS1-DAR-028`, `PASS1-EN-017`, `PASS1-EN-020`, `PASS1-FR-006` |
| **E4** | `gptq_b4_da1_sym0_c192_gs32` | `PASS1-FR-008` | `PASS1-AR-039`, `PASS1-DAR-026`, `PASS1-DAR-028` |

---

## 7. Synthèse d'aide à la décision (les 4 modèles restent tous sauvegardés sur Drive)

- **Configuration recommandée analytiquement** : **`E3` — `gptq_b4_da0_sym0_c192_gs64`**
- **Justification** : Meilleur score compromis sur Validation : score_val=2.7645 (Delta PPL Val=+1.71%, Test=+1.31%, pass@1=50.00%, Disque=5.703 Go).
- **Meilleur score Validation pur** : `gptq_b4_da0_sym0_c192_gs64` | **Meilleur Marlin** : `None` | **Meilleur `pass@1`** : `gptq_b4_da0_sym0_c192_gs64`
- **Rappel** : la décision finale revient à l'équipe. Les 4 dossiers complets sont conservés sur Google Drive ; il suffit de livrer celui que vous choisissez aux briques suivantes (vLLM / B4 / B6).

---

## 8. Inventaire des 4 modèles quantifiés sauvegardés sur Drive

| Exp | Dossier Google Drive | Disque (Go) | Marlin (vLLM L4) | Commande `vllm serve` prête à l'emploi |
| :---: | :--- | :---: | :---: | :--- |
| **E1** | `/content/drive/MyDrive/B2_Quantification_Finale_Moteur_Darija/modeles_quantifies/E1_gptq_b4_da0_sym1_c192_gs32` | `5.958` | `OUI` | `vllm serve /content/drive/MyDrive/B2_Quantification_Finale_Moteur_Darija/modeles_quantifies/E1_gptq_b4_da0_sym1_c192_gs32 --quantization gptq_marlin --dtype float16 --enable-lora` |
| **E2** | `/content/drive/MyDrive/B2_Quantification_Finale_Moteur_Darija/modeles_quantifies/E2_gptq_b4_da1_sym1_c192_gs32` | `5.958` | `Non` | `vllm serve /content/drive/MyDrive/B2_Quantification_Finale_Moteur_Darija/modeles_quantifies/E2_gptq_b4_da1_sym1_c192_gs32 --quantization gptq --dtype float16 --enable-lora` |
| **E3** | `/content/drive/MyDrive/B2_Quantification_Finale_Moteur_Darija/modeles_quantifies/E3_gptq_b4_da0_sym0_c192_gs64` | `5.703` | `Non` | `vllm serve /content/drive/MyDrive/B2_Quantification_Finale_Moteur_Darija/modeles_quantifies/E3_gptq_b4_da0_sym0_c192_gs64 --quantization gptq --dtype float16 --enable-lora` |
| **E4** | `/content/drive/MyDrive/B2_Quantification_Finale_Moteur_Darija/modeles_quantifies/E4_gptq_b4_da1_sym0_c192_gs32` | `5.958` | `Non` | `vllm serve /content/drive/MyDrive/B2_Quantification_Finale_Moteur_Darija/modeles_quantifies/E4_gptq_b4_da1_sym0_c192_gs32 --quantization gptq --dtype float16 --enable-lora` |
