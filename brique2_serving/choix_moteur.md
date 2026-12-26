# Choix du Moteur — Projet ILIACode (Brique 2 : `brique2_serving/`)

## Contexte & Pourquoi ne pas entraîner de zéro
Un moteur entraîné uniquement sur un dépôt interne ($D \approx 3 \times 10^5$ tokens) ne maîtrise ni l'écosystème Python ni nos langues (perplexité de 578,8 en français et 189,1 en darija). Pré-entraîner de zéro un modèle de classe 7B ($N = 7{,}61 \times 10^9$) sur $D = 2{,}35 \times 10^{13}$ tokens coûterait :
$$C \approx 6 N D \approx 1{,}1 \times 10^{24} \text{ FLOPs} \quad (\approx 340 \text{ années sur 1 GPU})$$

Nous retenons donc la voie des **poids ouverts (*open weights*)** hébergés sur notre propre GPU (souveraineté totale : aucune donnée ne quitte l'infrastructure), sélectionnés via la **grille en 7 étapes** où chaque filtre est tranché par un chiffre vérifiable.

---

## Étape 1 — Mémoire ($N \le N_{\max}$)
* **GPU cible :** NVIDIA L4 ($G = 24\text{ Go}$ ; $24{,}2\text{ Go}$ en base 10 / $22{,}5\text{ Gio}$).
* **Format publié (BF16 / FP16) :** $b = 2$ octets par paramètre ($M_{\text{poids}} = bN$).
* **Cache KV par token (GQA, $L=28$, $n_{kv}=4$, $d_{\text{tête}}=128$) :**
  $$m_{\text{token}} = 2 \times L \times n_{kv} \times d_{\text{tête}} \times b = 2 \times 28 \times 4 \times 128 \times 2 = 57\,344\text{ octets} \approx 56\text{ Ko/token}$$
* **Cache prévu ($M_{\text{cache}}$) :** 4 demandes de 8 192 tokens ($32\,768\text{ tokens} \times 56\text{ Ko}$) $\approx 1{,}88\text{ Go}$.
* **Part fixe ($M_{\text{fixe}}$) :** runtime CUDA et activations $\approx 1{,}5\text{ Go}$.
* **Taille maximale admissible en BF16 :**
  $$N_{\max} = \frac{G - M_{\text{cache}} - M_{\text{fixe}}}{b} = \frac{24 - 1{,}88 - 1{,}5}{2} \approx 10{,}3\text{ Mds de paramètres}$$

**Verdict Étape 1 :** Classe retenue **7 à 10 Mds** (tout modèle au-dessus, ex. Codestral 22B, est éliminé). La compression manuelle **GPTQ INT4** (Brique 2) réduira ensuite les poids de $15{,}2\text{ Go}$ à $\approx 5{,}5\text{ Go}$ pour libérer $15{,}1\text{ Go}$ de Cache KV.

---

## Étape 2 — Trouver (Filtres Hugging Face Hub)
Filtres appliqués sur `huggingface.co/models` :
1. **Tâche :** `Text Generation` (décodeur autorégressif).
2. **Paramètres :** `6B` à `10B` (sous $N_{\max} \approx 10{,}3\text{ Mds}$).
3. **Bibliothèque :** `Transformers` (format `Safetensors`).
4. **Licences :** libres (`apache-2.0`, `mit`).
5. **Spécialité :** mot-clé `coder`.
6. **Origine :** dépôts officiels des laboratoires uniquement (exclusion des copies quantifiées ou affinages tiers : GGUF, Unsloth, TheBloke, etc.).

**Candidats survivants :** `Qwen/Qwen2.5-Coder-7B` et `01-ai/Yi-Coder-9B`.

---

## Étape 3 — Licence (4 questions entreprise)
Vérification directe dans le fichier `LICENSE` de chaque dépôt (taille par taille, jamais par famille) :

| Critère entreprise | `Qwen2.5-Coder-7B` (`apache-2.0`) | `Yi-Coder-9B` (`apache-2.0`) | `Qwen2.5-Coder-3B` (`qwen-research`) |
| :--- | :---: | :---: | :---: |
| Usage commercial | Oui | Oui | **Non (éliminé)** |
| Modification (LoRA / GPTQ) | Oui | Oui | Restreint |
| Redistribution | Oui | Oui | Non |
| Obligations tenables | Oui (mention licence) | Oui (mention licence) | Non |

---

## Étape 4 — Savoir (Règle de Chinchilla $D \ge 20N$)
Un modèle ayant lu moins de $20$ tokens/paramètre est sous-entraîné (Hoffmann et al., 2022). Au-delà, un fort ratio $D/N$ permet d'atteindre une qualité élevée avec un modèle plus petit, donc moins coûteux en VRAM ($2N$) et en calcul ($2N$ FLOPs/token) à l'inférence :
* **`Qwen2.5-Coder-7B` :** $18\text{ T}$ (Qwen2.5) $+ 5{,}5\text{ T}$ (code) $= 23{,}5\text{ T}$ tokens pour $N = 7{,}61\text{ Mds} \Rightarrow \mathbf{D/N \approx 3\,092}$ tokens/paramètre.
* **`Yi-Coder-9B` :** $D \approx 6{,}3\text{ T}$ tokens pour $N = 8{,}8\text{ Mds} \Rightarrow D/N \approx 716$ tokens/paramètre.

Les deux passent largement le seuil $D \ge 20N$, avec un net avantage de densité d'apprentissage pour `Qwen2.5-Coder-7B`.

---

## Étape 5 — Qualité (Protocole égal & Bits par Caractère)
Comparaison **base contre base**, même protocole (Yu et al., 2024), avec incertitude statistique $\sigma_{\text{écart}} = \sqrt{\sigma_1^2 + \sigma_2^2}$ :

| Modèle (base) | $N$ | $D/N$ | HumanEval (`pass@1`) | HumanEval+ | MBPP (`pass@1`) | MBPP+ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Yi-Coder-9B` | 8,8 Mds | $\approx 716$ | 53,7 % | 46,3 % | 78,3 % | 64,6 % |
| **`Qwen2.5-Coder-7B`** | **7,61 Mds** | **3 092** | **61,6 %** | **53,0 %** | **76,9 %** | **62,9 %** |

* **HumanEval ($n=164$, $\sigma_{\text{écart}} \approx 5{,}4\text{ pts}$) :** avance de $+7{,}9\text{ pts}$ ($1{,}5\,\sigma_{\text{écart}}$) pour `Qwen2.5-Coder-7B`.
* **MBPP ($n=378$, $\sigma_{\text{écart}} \approx 3{,}0\text{ pts}$) :** écart de $1{,}4\text{ pt}$ ($0{,}5\,\sigma_{\text{écart}}$) $\rightarrow$ égalité statistique.
* **Validation interne en Bits par Caractère (BPC, indépendante du tokeniseur) :**
  * Code : **0,3 BPC** ($6\times$ mieux que le modèle NLP 4 à 1,8)
  * Anglais : **0,6 BPC** ($3\times$ mieux)
  * Français : **0,8 BPC** ($3\times$ mieux)
  * Darija : **1,7 BPC** (faible gain natif $\rightarrow$ justifie l'extension de vocabulaire $+399$ fusions BPE de la Brique 1).

---

## Étape 6 — Décider (Tableau récapitulatif)

| Candidat | Taille ($N$) | Licence | Savoir ($D/N$) | HumanEval | Verdict |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `Codestral 22B` | 22,2 Mds | Non commerciale | Non publié | — | Écarté (taille $> N_{\max}$) |
| `Qwen2.5-Coder-3B` | 3,09 Mds | `qwen-research` | 7 605 | — | Écarté (licence) |
| `Yi-Coder-9B` | 8,8 Mds | `apache-2.0` | $\approx 716$ | 53,7 % | Classé 2e |
| **`Qwen2.5-Coder-7B`** | **7,61 Mds** | **`apache-2.0`** | **3 092** | **61,6 %** | **Retenu** |
| `Qwen2.5-Coder-1.5B` | 1,54 Mds | `apache-2.0` | 15 260 | Témoin | Témoin ($\times 5$ plus petit) |

**Décision :** Nous retenons **`Qwen/Qwen2.5-Coder-7B-Instruct`** (variante conversationnelle/outils de `Qwen2.5-Coder-7B`) comme moteur de démarrage en phase parallèle (J1–J13), avant le **Swap en 1 ligne** vers `moteur_darija/` + `lora_iliacode/` livrés par la Brique 1. Il est plus léger de $1{,}2\text{ Md}$ que `Yi-Coder-9B`, possède le meilleur $D/N$, mène sur HumanEval et supporte nativement le français, l'anglais et l'arabe.

---

## Étape 7 — Adopter (Vérification `config.json` & mesures)
Paramètres vérifiés dans `config.json` :
* `hidden_size` ($d$) = `3584` | `num_hidden_layers` ($L$) = `28` | `vocab_size` ($|V|$) = `152064`
* `num_attention_heads` ($h$) = `28` ($d_h = 128$) | `num_key_value_heads` ($n_{kv}$) = `4` (GQA)
* `intermediate_size` = `18944` | `max_position_embeddings` = `32768` | `rope_theta` = `1000000`
* `tie_word_embeddings` = `false` (tables $E$ et $U$ distinctes) | `torch_dtype` = `bfloat16`

**Contrôles consignés après chargement et arbitrage final sur Colab NVIDIA L4 (24 Go) :**
* Nombre de paramètres comptés : `7 615 616 512` (~7,61 Mds)
* Poids mesurés (disque / VRAM) : `15,231 Go` / `14,36 GiB` en 16 bits (`moteur_darija/`) → **`5,958 Go` / `5,60 GiB`** après GPTQ INT4 (`E1_gptq_b4_da0_sym1_c192_gs32`, `112/112` couches sur `MarlinLinearKernel`)
* Cache KV réel vLLM : `83 968 tokens` (`5,12 GiB`) → **`245 760 tokens` (`13,74 GiB`, `×2,93`)**, soit **`79,3` requêtes ILIACode (3 100 t) simultanées** (vs `27,1`)
* Perplexité & qualité (`moteur_darija/` + `lora_iliacode`) : ΔPPL test **`+1,77 %`** (`8,1258 → 8,2695`, ΔBPB **`+0,83 %`**), `pass@1` **`35,0 %`** vs `37,5 %` (`0,23 σ_écart`, dans le bruit `< 2σ`, McNemar `p = 1,0000`), débit `B = 30` **`970,46 tok/s`** (`×2,55`), latence P95 **`5,806 s`** (`-58,1 %`) → **Verdict final : `ADOPTÉ` (4/4 PASS)**
