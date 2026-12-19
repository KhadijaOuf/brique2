# Choix du Moteur LLM — Grille de Décision en 7 Étapes (GenAI S1, S2 & S3)

> **Projet :** ILIACode (ENSA Fès — Filière ILIA)  
> **Brique 2 (`brique2_serving/`) — Étudiant 2.3**  
> **Moteur retenu :** **`Qwen/Qwen2.5-Coder-7B-Instruct`** (puis `moteur_darija/` compressé manuellement en **GPTQ INT4**)

---

## Synthèse Exécutive

Le choix du moteur de base pour ILIACode doit répondre simultanément à **quatre exigences** :
1. **Exceller en génération et débogage Python / `pytest`** tout en comprenant le **français, l'anglais et la darija/arabizi**.
2. **Tenir confortablement en VRAM GPU** sur la cible de référence du cours (**NVIDIA L4 24 Go**) comme sur notre environnement d'expérimentation (**Kaggle GPU T4 x2 — 2 × 15 Go**).
3. **Garantir la souveraineté totale** : poids ouverts sous licence permissive **Apache 2.0**, inférence auto-hébergée via **vLLM** sans appel API externe.
4. **Permettre la quantification manuelle GPTQ INT4** (calibrée sur nos propres données internes) et le chargement dynamique de notre adaptateur **LoRA `iliacode`**.

---

## Grille de Justification en 7 Étapes (GenAI S1)

### Étape 1 — Contrainte Mémoire GPU (L4 24 Go & Kaggle T4 x2)

| Paramètre architectural (`Qwen2.5-Coder-7B-Instruct`) | Valeur exacte |
| :--- | :--- |
| Nombre total de paramètres $N$ | $N \approx 7{,}61 \times 10^9$ (6,53 Mds linéaires + 1,09 Md embeddings $E, U$) |
| Architecture Transformer | $L = 28$ couches, $d = 3\,584$, $h = 28$ têtes, $n_{kv} = 4$ (**GQA**, $d_h = 128$) |
| Vocabulaire étendu (Brique 1) | $|V| = 152\,064$ ($151\,665$ d'origine $+ 399$ fusions BPE darija $\approx +5{,}7\text{ Mo}$) |
| Poids en **FP16** (2 octets/param.) | **15,2 Go** |
| Poids en **GPTQ INT4** (`bits=4, group_size=128`) | **5,5 Go** ($3{,}4\text{ Go}$ linéaires INT4 $+ 2{,}1\text{ Go}$ embeddings $E/U$ FP16) |
| Adaptateur **LoRA `iliacode`** ($r=8$ sur $W_Q, W_V$) | **5,0 Mo** ($2{,}52 \times 10^6$ paramètres — négligeable) |
| Coût Cache KV par token (grâce à GQA $n_{kv}=4$) | $M_{\text{token}} = 28 \times 2 \times 4 \times 128 \times 2 = \mathbf{57{,}3\text{ Ko / token}}$ (÷7 vs MHA) |

- **Sur NVIDIA L4 (24,2 Go, `--gpu-memory-utilization 0.9` = 21,7 Go alloués) :**
  - En FP16 : $21{,}7 - 15{,}2 - 1{,}0 = \mathbf{5{,}5\text{ Go}}$ de Cache KV ($\approx 96\,000$ tokens, seulement 11 conversations pleines à 8 192t).
  - En **GPTQ INT4 manuel** : $21{,}7 - 5{,}5 - 1{,}1 = \mathbf{15{,}1\text{ Go}}$ de Cache KV (**×2,75 d'espace libre**, soit **$263\,323$ tokens**, **16 457 pages** de 16 tokens, **32 conversations pleines à 8 192t** ou **84 requêtes réalistes** de ~3 100t).
- **Sur Kaggle GPU T4 x2 (2 × 15 Go = 30 Go total, CC 7.5) :**
  - L'évaluation FP16 de référence (15,2 Go) et la calibration GPTQ s'exécutent via `device_map="auto"` sur les deux T4 (30 Go) en `float16`.
  - Le modèle compressé **GPTQ INT4 (5,5 Go)** tient largement sur **un seul GPU T4 (15 Go)** avec plus de **7 Go de Cache KV libre**, ou sur les 2 T4 en parallèle.

---

### Étape 2 — Disponibilité sur le Hub & Écosystème Outillage

- Modèle officiel `Qwen/Qwen2.5-Coder-7B-Instruct` disponible publiquement sur Hugging Face (`safetensors`), sans formulaire d'accès restreint (*non-gated*).
- Support natif de première classe dans toute notre chaîne technique :
  - `transformers` + `peft` (extension BPE +399 et LoRA `darija` / `iliacode` en Brique 1),
  - `gptqmodel` (quantification manuelle INT4 par GPTQ avec balayage de `group_size` et tailles de calibration `128 / 192 / 256`),
  - `vLLM` (`--quantization gptq`, `--enable-lora`, `--enable-prefix-caching`, `guided_json` pour la boucle ReAct Brique 4).

---

### Étape 3 — Licence & Souveraineté

- **Licence : Apache 2.0** (l'une des licences open-source les plus permissives).
- Autorise librement l'adaptation métier (extension de vocabulaire darija, LoRA interne, quantification GPTQ sur corpus privé), le déploiement en entreprise et la redistribution interne **sans clause restrictive de seuil d'utilisateurs** (contrairement aux licences communautaires Llama) ni envoi de code vers une API cloud tierce.
- L'accès au serveur vLLM distant est protégé par clé secrète (`--api-key "$CLE_ILIACODE"`, rejet HTTP 401 systématique sans clé).

---

### Étape 4 — Calibration Chinchilla ($D \ge 20N$)

La loi d'échelle de Chinchilla (Hoffmann et al., 2022) fixe le seuil minimal d'entraînement optimal à $D \ge 20N$ tokens pour un modèle de $N$ paramètres :

- Pour $N = 7{,}61 \times 10^9$ paramètres :
  $$D_{\text{Chinchilla min}} = 20 \times 7{,}61 \times 10^9 = 152{,}2 \times 10^9 \text{ tokens } (\approx 152\text{ Mds})$$
- **Volume réel d'entraînement de `Qwen2.5-Coder-7B` :** **$5{,}5 \times 10^{12}$ tokens** (code source, textes techniques, données synthétiques et multilingues), soit :
  $$\frac{D}{N} = \frac{5{,}5 \times 10^{12}}{7{,}61 \times 10^9} \approx \mathbf{723\,N} \quad (\text{soit } \mathbf{36\times} \text{ le seuil minimal Chinchilla !})$$

**Conséquence directe pour la Brique 2 (GenAI S3) :** un modèle fortement sur-entraîné (*over-trained*) au-delà de Chinchilla concentre beaucoup d'information dans chaque poids, ce qui rend la **calibration GPTQ sur nos propres données internes** (tests sur 128, 192 et 256 extraits + recherche du `group_size` optimal) essentielle pour éviter toute dégradation de perplexité sur notre domaine (code Python + FR + Darija).

---

### Étape 5 — Qualité & Adéquation au Cahier des Charges ILIACode

- **Code & tests unitaires :** `Qwen2.5-Coder-7B-Instruct` domine sa catégorie 7B–8B sur les benchmarks standards (*HumanEval+*, *MBPP+*, *LiveCodeBench*, *MultiPL-E* Python) et suit rigoureusement les schémas JSON structurés (`guided_json` pour l'Agent ReAct).
- **Multilingue (FR / EN / Arabe-Darija) :** contrairement aux modèles purement anglophones de code, la famille Qwen2.5 dispose d'un large vocabulaire multilingue (151 665 tokens natifs, étendu à 152 064 en Brique 1), facilitant la compréhension de tickets mixtes FR/EN/Darija-Arabizi.
- **Fenêtre de contexte :** 128k tokens natifs, bornée proprement à **`--max-model-len 8192`** dans vLLM pour couvrir le budget complet d'une requête ILIACode ($\approx 3\,100$ tokens en moyenne : Prompt Système fixe + Canari 350t + Résumé mémoire asynchrone 250t + Passages RAG 1 000t + Historique 550t + Trace ReAct 600t + Réponse 350t).

---

### Étape 6 — Tableau Comparatif & Décision

| Critère | **Qwen2.5-Coder-7B-Instruct** | CodeLlama-7B-Instruct | Llama-3.1-8B-Instruct | Qwen2.5-Coder-14B-Instruct |
| :--- | :---: | :---: | :---: | :---: |
| **Paramètres $N$** | **7,61 B** | 6,74 B | 8,03 B | 14,7 B |
| **Poids FP16 / GPTQ INT4** | **15,2 Go / 5,5 Go** | 13,5 Go / 4,8 Go | 16,1 Go / 5,7 Go | 29,4 Go / ~9,5 Go |
| **Tient en FP16 + KV sur L4 (24 Go)** | **Oui** (et large en INT4) | Oui | Juste | **Non** (FP16 > 24 Go) |
| **Tient sur 1 GPU Kaggle T4 (15 Go) en INT4** | **Oui (~5,5 Go)** | Oui | Oui | Trop juste pour KV |
| **Licence** | **Apache 2.0** | Llama 2 Community | Llama 3.1 Community | Apache 2.0 |
| **Ratio Chinchilla ($D/N$)** | **~723 N (5,5T tok)** | ~370 N (2,5T tok) | ~1 860 N (15T tok) | ~374 N (5,5T tok) |
| **Attention GQA ($n_{kv}$)** | **Oui ($n_{kv}=4$, ÷7 KV)** | Non (MHA, KV ×7) | Oui ($n_{kv}=8$) | Oui ($n_{kv}=8$) |
| **Qualité Code Python + JSON** | **Excellent (SOTA 7B)** | Daté | Bon (généraliste) | Excellent |
| **Multilingue FR / Darija** | **Très bon** | Faible | Bon | Très bon |
| **Décision** | **RETENU** | Écarté | Écarté (licence + généraliste) | Écarté (VRAM/latence) |

---

### Étape 7 — Adoption, Quantification Manuelle & Dimensionnement vLLM

#### 1. Protocole expérimental GPTQ INT4 Manuel (Étudiant 2.1 — sur Kaggle)
- **Interdiction respectée :** aucun modèle AWQ pré-quantifié n'est téléchargé depuis Hugging Face. La quantification est exécutée manuellement via `brique2_serving/quantize_gptq.py` (`gptqmodel`, `bits=4`, `desc_act=False`, `sym=True`).
- **Balayage des tailles de calibration :** `128`, `192` et `256` extraits internes (nettoyés par `masquer_secrets` de Brique 5, dossiers confidentiels exclus).
- **Balayage du `group_size` des poids :** `-1` (*toute la ligne / per-channel*), `256`, `128`, `64` et `32` poids par groupe, avec mesure systématique de la **perplexité avant (FP16) vs après (GPTQ INT4)** et sélection automatique du `group_size` optimal (compromis $\Delta\text{PPL}\%$, VRAM et compatibilité vLLM/Marlin).

#### 2. Commande `vllm serve` justifiée par le calcul (GenAI S2)
```bash
vllm serve ./moteur_darija_gptq \
  --quantization gptq \
  --dtype half \
  --enable-lora --lora-modules iliacode=./lora_iliacode \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.9 \
  --block-size 16 \
  --max-num-seqs 32 \
  --enable-prefix-caching \
  --host 127.0.0.1 --port 8000 \
  --api-key "$CLE_ILIACODE"
```

| Option vLLM | Valeur | Justification mathématique (L4 24 Go & Kaggle T4) |
| :--- | :---: | :--- |
| `--quantization gptq` | INT4 | Poids $15{,}2 \to \mathbf{5{,}5\text{ Go}}$, libère **15,1 Go** de Cache KV sur L4 et accélère le décodage $\approx 2\times$. |
| `--dtype half` | FP16 | Indispensable sur **Kaggle Tesla T4 (CC 7.5)** qui ne supporte pas nativement `bfloat16`. |
| `--enable-lora` | `iliacode` | Adaptateur métier séparé ($r=8$, $\approx 5\text{ Mo}$), surcoût VRAM négligeable. |
| `--max-model-len` | `8192` | Couvre largement le budget requête ILIACode ($\approx 3\,100\text{ t}$ moy., 32 conv. pleines sur L4). |
| `--gpu-memory-utilization` | `0.9` | Alloue 90 % de la VRAM tout en préservant la marge CUDA/activations. |
| `--block-size` | `16` | *PagedAttention* : perte interne maximale bornée à $15 \times 57{,}3\text{ Ko} \approx \mathbf{0{,}86\text{ Mo}}$ par requête. |
| `--max-num-seqs` | `32` | *Continuous Batching* : sert **23 utilisateurs + 9 résumés mémoire** en parallèle à $\approx 30\text{ tok/s}$ ($\approx 950\text{ tok/s}$ global sur L4). |
| `--enable-prefix-caching` | activé | Réutilise instantanément le Cache KV du Prompt Système fixe + tours ReAct précédents. |
| `--api-key` | `$CLE_ILIACODE` | Bloque tout accès non autorisé (HTTP 401) derrière le tunnel `cloudflared`. |
