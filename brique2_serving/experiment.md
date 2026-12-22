# Protocole Expérimental GPTQ INT4 — ILIACode (Brique 2) — Version `smart27-v1.0`

> **Mise à jour post-Smoke Test Kaggle GPU T4 x2 (22 décembre 2026)**
> Le protocole initial de 60 configurations (`full60`) a été calibré expérimentalement par un **smoke test réel sur `2 × Tesla T4`**. Au vu des temps et quotas mesurés, le protocole retenu pour l'équipe est **`smart27` (27 configurations)**, réparties en **2 lots parallèles indépendants** (`exp1_exp2` et `exp3_exp4`) partageant **une seule configuration commune figée** (`brique2_serving/config_commune_smart27.json`).

---

## 1. Justification chiffrée : pourquoi `smart27` au lieu de `full60` ?

### Mesures réelles du Smoke Test (`Qwen/Qwen2.5-Coder-7B-Instruct`, Kaggle `2 × Tesla T4`)

| Élément mesuré | Valeur réelle | Conséquence méthodologique |
| :--- | :---: | :--- |
| GPU / VRAM totale | `2 × Tesla T4` (`31,28 Go`, `cc 7.5`) | `float16` obligatoire (`supports_bf16=False`, `supports_marlin=False` sur T4 ; Marlin actif sur L4 prod) |
| Disque libre `/kaggle/working` | **`20,94 Go`** | **4 checkpoints × `5,2–5,5 GiB` ≈ `22,5–23,6 Go` > `20,94 Go`** : nettoyage `/tmp` par run obligatoire |
| Baseline FP16 (éval PPL val) | **`4,0767`** en `82,9 s` (`1,38 min`) | Pic VRAM FP16 = `19,841 Go` (split sur 2 T4) |
| Borne rapide prod (`da0_sym1_c128_gs128`) | **`18,93 min`** \| **`5,2 GiB`** | `9,1 GiB` libres sur 1 seul T4 (`14,6 GiB`) |
| Borne lourde pire cas (`da1_sym0_c256_gs32`) | **`30,45 min`** \| **`5,5 GiB`** | `8,7 GiB` libres sur 1 seul T4 (`14,6 GiB`) |

### Projection Kaggle comparée (`smart27` vs `full60`)

| Scénario | Configs | Total GPU (min / **moy** / max) | Sessions Kaggle (≤ 10h30) | % quota hebdo 1 compte (30 h) | Décision |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`smart27`** | **27** | `9,2 h` / **`11,8 h`** / `14,4 h` | **1 – 2 sessions** | **`39 %`** *(max `48 %`)* | **RETENU** |
| `full60` | 60 | `20,4 h` / `26,2 h` / `32,0 h` | 3 sessions | `87 %` – `107 %` | Écarté (trop risqué sur 1 compte) |

---

## 2. Les 4 expériences (`smart27` = 27 configurations) & répartition équipe

### Configuration commune figée (`brique2_serving/config_commune_smart27.json`)
- **Modèle source** : `Qwen/Qwen2.5-Coder-7B-Instruct` *(swap en 1 ligne vers `moteur_darija/` dès livraison Brique 1)*.
- **Graine** : `seed = 42` | **Précision** : `bits = 4`, `true_sequential = True`, `damp_percent = 0.01`, `batch_size = 1`.
- **Séparation stricte 3 voies (anti-data-leakage, SHA-256 vérifié)** :
  1. **Calibration** : `depot_entreprise/` (Brique 3) uniquement, jeux imbriqués **`128 ⊂ 192 ⊂ 256`**, `max_seq_len = 1024`, secrets masqués.
  2. **Validation** : `eval_datasets_gptq/validation_ppl.json` (**88 textes**, ~13 197 tokens, 5 catégories : `code`, `fr`, `en`, `darija_arabizi`, `darija_ar`).
  3. **Test final (gelé)** : `eval_datasets_gptq/test_ppl.json` (**118 textes**, ~18 002 tokens) + `test_pass_at_1.jsonl` (**40 tâches exécutables**) + `bench_prompts_30.json` (**30 prompts vLLM**).

### Décomposition des 4 expériences en 2 lots parallèles

| Exp | Lot / Responsable | `desc_act` | `sym` | Plan de test | Nb configs | Marlin (L4) | Durée est. |
| :---: | :--- | :---: | :---: | :--- | :---: | :---: | :---: |
| **E1** | **Lot 1 — Moi (Membre A)** | `False` | `True` | Grille complète `3 × 5` (`calib ∈ {128,192,256}` × `gs ∈ {-1,256,128,64,32}`) | **15** | `True` | ~5,25 h |
| **E2** | **Lot 1 — Moi (Membre A)** | `True` | `True` | Ablation contrôlée (`calib = 192`, `gs ∈ {-1,128,64,32}`) | **4** | `True` | ~1,60 h |
| **E3** | **Lot 2 — Amie (Membre B)** | `False` | `False` | Ablation contrôlée (`calib = 192`, `gs ∈ {-1,128,64,32}`) | **4** | `False` | ~1,50 h |
| **E4** | **Lot 2 — Amie (Membre B)** | `True` | `False` | Ablation contrôlée (`calib = 192`, `gs ∈ {-1,128,64,32}`) | **4** | `False` | ~2,00 h |
| **Total** | **2 notebooks parallèles** | — | — | **Grille `smart27` complète** | **27** | — | **~10,35 h** *(en ~6,8 h muraux en parallèle !)* |

*Logique de découpage* : le **Lot 1** couvre l'ensemble de la piste **`sym=True` (compatible Marlin)** ; le **Lot 2** couvre l'ensemble de la piste **`sym=False` (asymétrique, non-Marlin)**. Les deux membres peuvent exécuter leurs notebooks **en même temps**.

---

## 3. Correctifs de compatibilité intégrés nativement (`GPTQModel 7.15+` / Tesla T4)

Aucun patch manuel n'est nécessaire dans les notebooks. `smart27_runner.py` applique automatiquement :
1. **Suppression de `token=`** dans `GPTQModel.load(...)` (le jeton passe via `HF_TOKEN`).
2. **Conversion `device_map="auto"` → `device="cuda:0"`** (compatibilité chargeur natif `GPTQModel 7.x`).
3. **Encapsulation `CalibrationConfig(dataset=..., batch_size=...)`** dans `model.quantize(...)`.
4. **Forçage automatique de `torch.float16`** sur GPU pre-Ampere (Tesla T4, `cc 7.5 < 8.0`) lors du rechargement pour l'évaluation PPL et le sanity check de génération (évite le crash `BFloat16 GEMM`).

---

## 4. Règle de sélection interne pré-enregistrée (avant lecture des résultats)

Pour chacune des 4 expériences (`E1`, `E2`, `E3`, `E4`), on retient **un gagnant interne** selon :
1. Compatibilité vLLM obligatoire (`compatible_vllm == True`).
2. Dégradation de perplexité sur **Validation** bornée : **`Δ PPL ≤ +2,0 %`** par rapport à FP16.
3. Empreinte mémoire bornée : **`taille_disque_go ≤ 6,5 Go`**.
4. Minimisation du score de compromis :
   $$\text{score} = \Delta\text{PPL (\%)} + 1{,}5 \times \max(0,\; \text{taille\_disque\_go} - 5{,}0)$$
   *(Départage : plus faible `taille_disque_go`, puis `group_size` le plus grand / `-1`, puis `n_calibration` le plus petit.)*

---

## 5. Sauvegarde incrémentale, livrables & reprise

Chaque notebook écrit de façon **atomique** (`*.tmp → os.replace`) après **chaque** configuration terminée :
- **Lot 1 (`pack_exp1_exp2_moi.zip`)** : `resultats_exp1_exp2.json` + **`bilan_exp1_exp2.md`** + `splits_manifest.json`.
- **Lot 2 (`pack_exp3_exp4_amie.zip`)** : `resultats_exp3_exp4.json` + **`bilan_exp3_exp4.md`** + `splits_manifest.json`.

En cas d'interruption Kaggle, relancer la Cellule 5 reprend automatiquement là où le run s'est arrêté sans refaire les configurations déjà terminées.

---

## 6. Fusion, comparaison finale & test gelé

Une fois les deux lots terminés :
```python
from brique2_serving.smart27_runner import fusionner_et_comparer_lots

fusionner_et_comparer_lots(
    json_exp1_exp2="resultats_exp1_exp2.json",
    json_exp3_exp4="resultats_exp3_exp4.json",
    output_json="resultats_smart27_fusionnes.json",
    output_md="comparaison_finale_smart27.md",
)
```
Le script vérifie automatiquement l'égalité de `model_in`, de `seed`, et la cohérence de la baseline FP16 (écart ≤ `0,05`), puis génère le tableau comparatif complet des **27 configs** et des **4 gagnants internes**.

Enfin, **une seule fois** après gel des 4 gagnants :
- Évaluation **PPL globale et par catégorie** (ou **bits par octet** si comparaison inter-tokeniseurs) sur `test_ppl.json`.
- Évaluation fonctionnelle **`pass@1`** (`n = 40` tâches exécutables, erreur-type $\sqrt{p(1-p)/n}$, IC de Wilson 95 %, test apparié exact de McNemar).
- Benchmark serveur **vLLM** (`bench_30req.py` sur `bench_prompts_30.json` : latence TTFT, ms/token, tokens/s en Batch=1 et Batch=30, `guided_json`).
- La **décision finale du modèle de production** reste prise par l'équipe à partir de ces tableaux (en privilégiant `E1` si l'écart qualité avec `E2/E3/E4` est non significatif, car `E1` bénéficie de l'accélération Marlin sur L4).
