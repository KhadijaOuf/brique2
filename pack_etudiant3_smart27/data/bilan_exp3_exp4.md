# Bilan Expériences E3 & E4 (Piste `sym=False` / Asymétrique)

- **Run ID** : `smart27_exp3_exp4_v1`
- **Protocole** : `smart27-v1.0` | **Date mise à jour (UTC)** : `2026-12-23T00:42:07.454881+00:00`
- **Modèle source** : `Qwen/Qwen2.5-Coder-7B-Instruct` | **Graine** : `42`
- **GPU détecté** : `2x` — VRAM totale `31.28 Go`
- **Avancement** : **`8` terminées** | **`0` échecs** | `8` enregistrées
- **Règle de sélection pré-enregistrée** : vLLM obligatoire=`True`, Δ PPL ≤ `2.0%`, VRAM ≤ `6.5 Go`, score = `delta_ppl_pct + 1.5 * max(0.0, taille_disque_go - 5.0)`

## 1. Référence Baseline FP16 (Validation)

- **PPL globale FP16** : **`7.5585`** | Tokens évalués : `11972` | Temps éval : `29.82 s` | Pic VRAM : `19.841 Go`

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
| **E3** | `gptq_b4_da0_sym0_c192_gs64` | `admissible` | `False` | `False` | 192 | `64` | **7.6759** | +1.55% | 5.703 | `2.6045` | `False` |
| **E4** | `gptq_b4_da1_sym0_c192_gs32` | `admissible` | `True` | `False` | 192 | `32` | **7.6277** | +0.92% | 5.958 | `2.357` | `False` |

## 3. Tableau complet des configurations évaluées

| Exp | Config ID | `desc_act` | `sym` | Calib | `group_size` | Statut | Total (min) | Disque (Go) | PPL Val | Δ PPL (%) | Marlin | Gen OK |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| E3 | `gptq_b4_da0_sym0_c192_gsrow` | `False` | `False` | 192 | `-1` | `termine` | 17.39 | 5.451 | 8.184 | +8.28% | `False` | OUI |
| E3 | `gptq_b4_da0_sym0_c192_gs128` | `False` | `False` | 192 | `128` | `termine` | 14.23 | 5.575 | 7.6952 | +1.81% | `False` | OUI |
| E3 | `gptq_b4_da0_sym0_c192_gs64` | `False` | `False` | 192 | `64` | `termine` | 19.19 | 5.703 | 7.6759 | +1.55% | `False` | OUI |
| E3 | `gptq_b4_da0_sym0_c192_gs32` | `False` | `False` | 192 | `32` | `termine` | 19.91 | 5.958 | 7.658 | +1.32% | `False` | OUI |
| E4 | `gptq_b4_da1_sym0_c192_gsrow` | `True` | `False` | 192 | `-1` | `termine` | 14.1 | 5.451 | 8.065 | +6.70% | `False` | OUI |
| E4 | `gptq_b4_da1_sym0_c192_gs128` | `True` | `False` | 192 | `128` | `termine` | 14.37 | 5.575 | 7.7444 | +2.46% | `False` | OUI |
| E4 | `gptq_b4_da1_sym0_c192_gs64` | `True` | `False` | 192 | `64` | `termine` | 19.47 | 5.703 | 7.6735 | +1.52% | `False` | OUI |
| E4 | `gptq_b4_da1_sym0_c192_gs32` | `True` | `False` | 192 | `32` | `termine` | 20.2 | 5.958 | 7.6277 | +0.92% | `False` | OUI |

## 4. Détail PPL (Δ %) par catégorie

| Exp | Config ID | `code` | `darija_ar` | `darija_arabizi` | `en` | `fr` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| E3 | `gptq_b4_da0_sym0_c192_gsrow` | 2.203 (+2.1%) | 66.0201 (+8.8%) | 103.6162 (+8.8%) | 38.5622 (+10.3%) | 12.1524 (+9.9%) |
| E3 | `gptq_b4_da0_sym0_c192_gs128` | 2.1648 (+0.3%) | 61.9896 (+2.2%) | 97.816 (+2.7%) | 35.7068 (+2.1%) | 11.1605 (+0.9%) |
| E3 | `gptq_b4_da0_sym0_c192_gs64` | 2.163 (+0.2%) | 61.3609 (+1.1%) | 97.4116 (+2.2%) | 36.6768 (+4.9%) | 11.0346 (-0.2%) |
| E3 | `gptq_b4_da0_sym0_c192_gs32` | 2.1728 (+0.7%) | 60.7321 (+0.1%) | 95.9808 (+0.7%) | 36.0491 (+3.1%) | 11.2295 (+1.6%) |
| E4 | `gptq_b4_da1_sym0_c192_gsrow` | 2.2157 (+2.7%) | 64.8824 (+6.9%) | 104.4316 (+9.6%) | 38.5235 (+10.2%) | 11.6732 (+5.6%) |
| E4 | `gptq_b4_da1_sym0_c192_gs128` | 2.1757 (+0.8%) | 61.0167 (+0.6%) | 97.21 (+2.0%) | 35.9967 (+3.0%) | 11.1437 (+0.8%) |
| E4 | `gptq_b4_da1_sym0_c192_gs64` | 2.1745 (+0.8%) | 60.7388 (+0.1%) | 97.4984 (+2.3%) | 36.1264 (+3.3%) | 11.2594 (+1.8%) |
| E4 | `gptq_b4_da1_sym0_c192_gs32` | 2.1645 (+0.3%) | 61.2286 (+0.9%) | 94.9177 (-0.4%) | 35.9671 (+2.9%) | 11.201 (+1.3%) |
