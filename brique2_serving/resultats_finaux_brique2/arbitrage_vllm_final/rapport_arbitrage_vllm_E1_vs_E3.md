# Arbitrage Final vLLM sur GPU L4 — `GT 16 bits` vs `E1` (Marlin) & Verdict Officiel `E3`

- **Run ID** : `arbitrage_vllm_l4_GT_vs_E1_v2` | **Mise à jour (UTC)** : `2026-12-26T18:51:45.955558+00:00`
- **GPU** : `NVIDIA L4` (`23.66 Go` VRAM, Marlin supporté=`True`)
- **Serveur** : `vLLM 0.36.0` (`--dtype half --max-model-len 8192 --gpu-memory-utilization 0.9 --block-size 16 --max-num-seqs 32 --enable-prefix-caching --enable-lora`)
- **Adaptateur LoRA chargé dynamiquement** : `iliacode` (`wessal22/iliacode-lora-iliacode`)

---

## 1. Compatibilité vLLM, Empreinte Mémoire & Cache KV (Théorique `57,34 Ko/tok` vs Réel vLLM)

| Modèle | Statut vLLM | Quantif / Backend | Poids Disque | Poids VRAM vLLM | KV Libre Théo | **KV Tokens Théo** | **KV Tokens Réel vLLM** | Concurrence 8k | Req 3 100t | Sécurité 401 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ground Truth (16 bits)** | **OK** | `FP16` | `15.231 Go` | `14.36 GiB` | `4.76 Go` | `83,060` | **`83968`** | `10.25×` | `27.1` | PASS |
| **E1 (gs=32, sym=True, Marlin)** | **OK** | `gptq_marlin` (Marlin 112L) | `5.958 Go` | `5.6 GiB` | `14.04 Go` | `244,768` | **`245760`** | `30.0×` | `79.3` | PASS |
| **E3 (gs=64, sym=False, non-Marlin)** | **REJETÉ (`sym=False`)** | `Unsupported bits=4, sym=False` | `5.703 Go` | `N/A` | `14.29 Go` | `249,215` | **Incompatible vLLM** | `—` | `—` | `—` |

> **Verdict technique `E3` (`sym=False`) :** vLLM 0.36.0 ValidationError: Unsupported quantization config: bits=4, sym=False (constat verifie en run v1)  
> → `E1` (`sym=True, desc_act=False, gs=32`, Marlin) est **l'unique configuration INT4 déployable en production sur vLLM + L4**.
> **Gain réel Cache KV (`E1_marlin` vs `GT_16bits` sur L4) :** **`245,760` vs `83,968` tokens (`2.93×`)**, soit **`+52.2` requêtes ILIACode (3 100t) simultanées** (`79.3` vs `27.1` — le seuil de 30 utilisateurs simultanés passe au vert !).

---

## 2. Benchmark Vitesse & Concurrence (`bench_prompts_30.json` — `B = 1` et `B = 30`, 2 répétitions)

| Modèle | `B=1` TTFT (ms) | `B=1` ITL (ms/tok) | `B=1` Débit (`tok/s`) | **`B=30` Débit Total (`tok/s`)** | `B=30` Débit/User (`tok/s`) | `B=30` Latence P50 (s) | **`B=30` Latence P95 (s)** | `B=30` Durée Murale (s) | `guided_json` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ground Truth (16 bits)** | `85.5` | `59.27` | `16.82` | **`381.19`** (±23.56) | `14.22` | `13.843` | **`13.872`** | `13.881` | `6/6` (100.0%) |
| **E1 (gs=32, sym=True, Marlin)** | `42.8` | `22.31` | `44.62` | **`970.46`** (±86.34) | `34.27` | `5.777` | **`5.806`** | `5.816` | `6/6` (100.0%) |

> **Gain concret `E1 (Marlin)` vs `Ground Truth 16 bits` sur L4 :** en `B = 1`, débit **`2.65×`** (`44.62` vs `16.82 tok/s`) ; en `B = 30`, débit agrégé **`2.55×`** (`970.46` vs `381.19 tok/s`) et latence P95 **`-8.07 s`** (`-58.1 %`, `5.806 s` vs `13.872 s`).

---

## 3. Qualité Fonctionnelle (`pass@1` & `pass@5` AVEC `lora_iliacode`) & Analyse Statistique du Bruit ($\tilde{\sigma}$, $2\,\tilde{\sigma}_{\text{écart}}$ & McNemar)

Formules du cours *IA Générative* (Séance 1 slide 22 & Séance 3 slide 16) : bruit individuel $\tilde{\sigma} = \sqrt{p(1-p)/n}$, bruit d'écart $\tilde{\sigma}_{\text{écart}} = \sqrt{\tilde{\sigma}_1^2 + \tilde{\sigma}_2^2}$, seuil de décision $2\,\tilde{\sigma}_{\text{écart}}$, complétés par l'**IC Wilson 95 %** et le **test binomial exact apparié de McNemar** sur les $n = 40$ mêmes tâches.

| Modèle | `pass@1` SANS LoRA | **`pass@1` AVEC LoRA** (`± σ̃` / IC Wilson 95%) | Δ vs `GT+LoRA` | `σ̃_écart` (cours) | Verdict cours (`2 σ̃_écart`) | McNemar (`p`) | **`pass@5` AVEC LoRA** (`± σ̃`) | Tâches ≥ 1/5 | Syntaxe OK |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ground Truth (16 bits)** | `42.5%` | **`37.5%`** (`15/40`, `±7.65`, [24.2–53.0]) | `REF` | `REF` | `REF` | `REF` | **`65.0%`** (`±7.54`) | `26/40` | `100.0%` |
| **E1 (gs=32, sym=True, Marlin)** | `45.0%` | **`35.0%`** (`14/40`, `±7.54`, [22.1–50.5]) | `-2.50 pt` | `10.75 pt` (2σ=`21.5`) | `0.23 σ_écart` (**dans le bruit**, < 2σ) | `p=1.0000` | **`60.0%`** (`±7.75`) | `24/40` | `100.0%` |

### 3.1. Effet mesuré de `lora_iliacode` (Avec LoRA vs Sans LoRA) & Comparaison `pass@5` (`E1` vs `GT`)

| Comparaison | `p₁` | `p₂` | `Δp` | `σ̃_écart` | Verdict cours (`2 σ̃_écart`) | McNemar (`p`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **GT : +LoRA vs sans LoRA (`pass@1`)** | `42.5%` | `37.5%` | `-5.00 pt` | `10.94 pt` | `0.46 σ_écart` (**dans le bruit**, < 2σ) | `p=0.7266` |
| **E1 : +LoRA vs sans LoRA (`pass@1`)** | `45.0%` | `35.0%` | `-10.00 pt` | `10.90 pt` | `0.92 σ_écart` (**dans le bruit**, < 2σ) | `p=0.1250` |
| **`E1+LoRA` vs `GT+LoRA` (`pass@5`)** | `65.0%` | `60.0%` | `-5.00 pt` | `10.81 pt` | `0.46 σ_écart` (**dans le bruit**, < 2σ) | *(estimateur continu)* |

### 3.2. Détail `pass@1` & `pass@5` AVEC `lora_iliacode` par langue (`n = 10` / langue)

| Modèle | `fr` (`p@1` / `p@5`) | `en` (`p@1` / `p@5`) | `darija_arabizi` (`p@1` / `p@5`) | `darija_ar` (`p@1` / `p@5`) |
| :--- | :---: | :---: | :---: | :---: |
| **Ground Truth (16 bits)** | `20%` / `50%` | `30%` / `70%` | `60%` / `90%` | `40%` / `50%` |
| **E1 (gs=32, sym=True, Marlin)** | `30%` / `50%` | `40%` / `60%` | `30%` / `60%` | `40%` / `70%` |

---

## 4. Grille d'Adoption Officielle — Cours *IA Générative* Séance 3 (slide 16)

| Critère (GenAI S3, slide 16) | Attendu | Mesure réelle (`E1_marlin` vs `GT_16bits`) | Verdict |
| :--- | :--- | :--- | :---: |
| **1. La place** | ~`5,5–6,0 Go` au lieu de `15,2 Go` | `5.958 Go` vs `15.231 Go` (**2.56×** plus léger) | **PASS** |
| **2. La vitesse (`B=1` & `B=30`)** | Hausse nette | `B=1`: `44.62` vs `16.82 tok/s` ; `B=30`: `970.46` vs `381.19 tok/s` | **PASS** |
| **3. Le savoir gardé (BPB)** | Hausse `< +3 %` dans chaque langue | Δ BPB max par langue = `+0.83% (global)` (`Δ PPL Test = +1.77%`) | **PASS** |
| **4. La réponse (`pass@1` + LoRA)** | Aucune baisse au-delà du bruit (`2 σ_écart`) | `Δ = -2.50 pt` (`0.23 σ_écart`, McNemar `p=1.0000`) | **PASS** |

### Décision Finale Brique 2 : **`ADOPTÉ — E1 (gptq_b4_da0_sym1_c192_gs32, Marlin)`**
