# Bilan Expériences E1 & E2 (Piste `sym=True` / Marlin)

- **Run ID** : `smart27_exp1_exp2_v1`
- **Protocole** : `smart27-v1.0` | **Date mise à jour (UTC)** : `2026-12-22T22:40:12.089087+00:00`
- **Modèle source** : `Qwen/Qwen2.5-Coder-7B-Instruct` | **Graine** : `42`
- **GPU détecté** : `2x` — VRAM totale `31.28 Go`
- **Avancement** : **`19` terminées** | **`0` échecs** | `19` enregistrées
- **Règle de sélection pré-enregistrée** : vLLM obligatoire=`True`, Δ PPL ≤ `2.0%`, VRAM ≤ `6.5 Go`, score = `delta_ppl_pct + 1.5 * max(0.0, taille_disque_go - 5.0)`

## 1. Référence Baseline FP16 (Validation)

- **PPL globale FP16** : **`7.5585`** | Tokens évalués : `11972` | Temps éval : `29.97 s` | Pic VRAM : `19.841 Go`

| Catégorie | PPL FP16 | Tokens évalués |
| :--- | :---: | :---: |
| `code` | **2.1581** | 5716 |
| `darija_ar` | **60.6691** | 1590 |
| `darija_arabizi` | **95.274** | 1653 |
| `en` | **34.9652** | 1159 |
| `fr` | **11.0559** | 1846 |

## 2. Gagnants internes retenus par expérience

| Exp | Config ID gagnante | Statut sélection | `desc_act` | `sym` | Calib | `group_size` | PPL Val | Δ PPL (%) | Disque (Go) | Score | Marlin |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **E1** | `gptq_b4_da0_sym1_c192_gs32` | `admissible` | `False` | `True` | 192 | `32` | **7.6573** | +1.31% | 5.958 | `2.747` | `True` |
| **E2** | `gptq_b4_da1_sym1_c192_gs32` | `admissible` | `True` | `True` | 192 | `32` | **7.6502** | +1.21% | 5.958 | `2.647` | `False` |

## 3. Tableau complet des configurations évaluées

| Exp | Config ID | `desc_act` | `sym` | Calib | `group_size` | Statut | Total (min) | Disque (Go) | PPL Val | Δ PPL (%) | Marlin | Gen OK |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| E1 | `gptq_b4_da0_sym1_c128_gsrow` | `False` | `True` | 128 | `-1` | `termine` | 13.49 | 5.451 | 8.2845 | +9.61% | `True` | OUI |
| E1 | `gptq_b4_da0_sym1_c128_gs256` | `False` | `True` | 128 | `256` | `termine` | 11.84 | 5.512 | 7.8646 | +4.05% | `False` | OUI |
| E1 | `gptq_b4_da0_sym1_c128_gs128` | `False` | `True` | 128 | `128` | `termine` | 11.46 | 5.575 | 7.804 | +3.25% | `True` | OUI |
| E1 | `gptq_b4_da0_sym1_c128_gs64` | `False` | `True` | 128 | `64` | `termine` | 17.05 | 5.703 | 7.7783 | +2.91% | `True` | OUI |
| E1 | `gptq_b4_da0_sym1_c128_gs32` | `False` | `True` | 128 | `32` | `termine` | 17.12 | 5.958 | 7.7307 | +2.28% | `True` | OUI |
| E1 | `gptq_b4_da0_sym1_c192_gsrow` | `False` | `True` | 192 | `-1` | `termine` | 12.94 | 5.451 | 8.3601 | +10.61% | `True` | OUI |
| E1 | `gptq_b4_da0_sym1_c192_gs256` | `False` | `True` | 192 | `256` | `termine` | 13.46 | 5.512 | 7.883 | +4.29% | `False` | OUI |
| E1 | `gptq_b4_da0_sym1_c192_gs128` | `False` | `True` | 192 | `128` | `termine` | 13.1 | 5.575 | 7.8397 | +3.72% | `True` | OUI |
| E1 | `gptq_b4_da0_sym1_c192_gs64` | `False` | `True` | 192 | `64` | `termine` | 18.67 | 5.703 | 7.7707 | +2.81% | `True` | OUI |
| E1 | `gptq_b4_da0_sym1_c192_gs32` | `False` | `True` | 192 | `32` | `termine` | 18.94 | 5.958 | 7.6573 | +1.31% | `True` | OUI |
| E1 | `gptq_b4_da0_sym1_c256_gsrow` | `False` | `True` | 256 | `-1` | `termine` | 14.66 | 5.451 | 8.2326 | +8.92% | `True` | OUI |
| E1 | `gptq_b4_da0_sym1_c256_gs256` | `False` | `True` | 256 | `256` | `termine` | 15.12 | 5.512 | 7.7963 | +3.15% | `False` | OUI |
| E1 | `gptq_b4_da0_sym1_c256_gs128` | `False` | `True` | 256 | `128` | `termine` | 14.69 | 5.575 | 7.8145 | +3.39% | `True` | OUI |
| E1 | `gptq_b4_da0_sym1_c256_gs64` | `False` | `True` | 256 | `64` | `termine` | 20.03 | 5.703 | 7.7515 | +2.55% | `True` | OUI |
| E1 | `gptq_b4_da0_sym1_c256_gs32` | `False` | `True` | 256 | `32` | `termine` | 20.62 | 5.958 | 7.7325 | +2.30% | `True` | OUI |
| E2 | `gptq_b4_da1_sym1_c192_gsrow` | `True` | `True` | 192 | `-1` | `termine` | 13.04 | 5.451 | 8.1996 | +8.48% | `False` | OUI |
| E2 | `gptq_b4_da1_sym1_c192_gs128` | `True` | `True` | 192 | `128` | `termine` | 13.24 | 5.575 | 7.8441 | +3.78% | `False` | OUI |
| E2 | `gptq_b4_da1_sym1_c192_gs64` | `True` | `True` | 192 | `64` | `termine` | 18.34 | 5.703 | 7.7285 | +2.25% | `False` | OUI |
| E2 | `gptq_b4_da1_sym1_c192_gs32` | `True` | `True` | 192 | `32` | `termine` | 18.7 | 5.958 | 7.6502 | +1.21% | `False` | OUI |

## 4. Détail PPL (Δ %) par catégorie

| Exp | Config ID | `code` | `darija_ar` | `darija_arabizi` | `en` | `fr` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| E1 | `gptq_b4_da0_sym1_c128_gsrow` | 2.2249 (+3.1%) | 65.6937 (+8.3%) | 107.3704 (+12.7%) | 38.9014 (+11.3%) | 12.1042 (+9.5%) |
| E1 | `gptq_b4_da0_sym1_c128_gs256` | 2.1797 (+1.0%) | 63.6069 (+4.8%) | 101.9892 (+7.0%) | 37.4371 (+7.1%) | 11.4517 (+3.6%) |
| E1 | `gptq_b4_da0_sym1_c128_gs128` | 2.1855 (+1.3%) | 63.4835 (+4.6%) | 98.5809 (+3.5%) | 36.8609 (+5.4%) | 11.6597 (+5.5%) |
| E1 | `gptq_b4_da0_sym1_c128_gs64` | 2.1848 (+1.2%) | 62.8248 (+3.5%) | 99.302 (+4.2%) | 36.8561 (+5.4%) | 11.1966 (+1.3%) |
| E1 | `gptq_b4_da0_sym1_c128_gs32` | 2.1761 (+0.8%) | 61.5126 (+1.4%) | 97.6393 (+2.5%) | 36.344 (+3.9%) | 11.3029 (+2.2%) |
| E1 | `gptq_b4_da0_sym1_c192_gsrow` | 2.2269 (+3.2%) | 66.6021 (+9.8%) | 109.6202 (+15.1%) | 39.0851 (+11.8%) | 12.177 (+10.1%) |
| E1 | `gptq_b4_da0_sym1_c192_gs256` | 2.1953 (+1.7%) | 62.7019 (+3.4%) | 101.3984 (+6.4%) | 36.9869 (+5.8%) | 11.3314 (+2.5%) |
| E1 | `gptq_b4_da0_sym1_c192_gs128` | 2.1775 (+0.9%) | 62.8999 (+3.7%) | 99.0193 (+3.9%) | 37.0346 (+5.9%) | 11.3506 (+2.7%) |
| E1 | `gptq_b4_da0_sym1_c192_gs64` | 2.1851 (+1.2%) | 62.2005 (+2.5%) | 97.8696 (+2.7%) | 36.0697 (+3.2%) | 11.1725 (+1.1%) |
| E1 | `gptq_b4_da0_sym1_c192_gs32` | 2.1704 (+0.6%) | 60.8472 (+0.3%) | 97.4999 (+2.3%) | 35.7257 (+2.2%) | 11.1732 (+1.1%) |
| E1 | `gptq_b4_da0_sym1_c256_gsrow` | 2.2081 (+2.3%) | 67.112 (+10.6%) | 110.8319 (+16.3%) | 39.038 (+11.7%) | 12.0364 (+8.9%) |
| E1 | `gptq_b4_da0_sym1_c256_gs256` | 2.1758 (+0.8%) | 64.3515 (+6.1%) | 100.1321 (+5.1%) | 36.4761 (+4.3%) | 11.4335 (+3.4%) |
| E1 | `gptq_b4_da0_sym1_c256_gs128` | 2.1863 (+1.3%) | 63.0614 (+3.9%) | 98.2552 (+3.1%) | 36.4011 (+4.1%) | 11.2897 (+2.1%) |
| E1 | `gptq_b4_da0_sym1_c256_gs64` | 2.1814 (+1.1%) | 62.1998 (+2.5%) | 97.475 (+2.3%) | 36.3133 (+3.9%) | 11.2294 (+1.6%) |
| E1 | `gptq_b4_da0_sym1_c256_gs32` | 2.1701 (+0.6%) | 61.1367 (+0.8%) | 97.278 (+2.1%) | 36.6492 (+4.8%) | 11.389 (+3.0%) |
| E2 | `gptq_b4_da1_sym1_c192_gsrow` | 2.2142 (+2.6%) | 66.1855 (+9.1%) | 107.9591 (+13.3%) | 37.0021 (+5.8%) | 12.1226 (+9.7%) |
| E2 | `gptq_b4_da1_sym1_c192_gs128` | 2.1818 (+1.1%) | 63.1806 (+4.1%) | 97.774 (+2.6%) | 37.438 (+7.1%) | 11.2986 (+2.2%) |
| E2 | `gptq_b4_da1_sym1_c192_gs64` | 2.172 (+0.6%) | 62.8561 (+3.6%) | 96.9207 (+1.7%) | 37.1922 (+6.4%) | 11.2584 (+1.8%) |
| E2 | `gptq_b4_da1_sym1_c192_gs32` | 2.16 (+0.1%) | 61.1291 (+0.8%) | 96.5946 (+1.4%) | 35.4601 (+1.4%) | 11.0285 (-0.2%) |
