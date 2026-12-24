# Pack d'analyse & présentation — Brique 2 GPTQ (`smart27`) pour l'Étudiant 3

Ce dossier contient **tout le nécessaire** pour fusionner, reproduire, visualiser et expliquer les résultats finaux des **27 configurations GPTQ** (Expériences E1, E2, E3 et E4).

**Aucun GPU n'est requis** : tout s'exécute en quelques secondes sur PC local, VS Code, Google Colab ou Kaggle.

## Contenu du pack

| Fichier / Dossier | Description |
| :--- | :--- |
| `analyse_comparaison_smart27_etudiant3.ipynb` | **Notebook principal autonome** : fusionne E1+E2 & E3+E4, vérifie l'équité scientifique, sélectionne les 4 gagnants, affiche tous les tableaux, génère les 4 graphiques et résume les effets clés. |
| `rapport_smart27_final.pdf` | Rapport final prêt à lire/partager (4 pages, style académique LaTeX sobre). |
| `config_commune_smart27.json` | Paramètres communs du protocole `smart27-v1.0` et règle de sélection pré-enregistrée. |
| `data/resultats_exp1_exp2.json` | Résultats bruts du Lot 1 (**19 configs** : E1 & E2, piste `sym=True`). |
| `data/resultats_exp3_exp4.json` | Résultats bruts du Lot 2 (**8 configs** : E3 & E4, piste `sym=False`). |
| `data/bilan_exp1_exp2.md`, `data/bilan_exp3_exp4.md` | Bilans Markdown bruts produits par Kaggle. |
| `data/splits_manifest_exp*.json` | Manifestes des splits Calibration / Validation (anti-fuite). |

## Comment exécuter

1. Décompresser `pack_etudiant3_smart27.zip`.
2. Ouvrir **`analyse_comparaison_smart27_etudiant3.ipynb`** dans Jupyter, VS Code, Colab ou Kaggle.
3. Cliquer sur **Run All** (dépendances minimales : `numpy`, `matplotlib`, et `pandas` en option).
4. Les livrables générés apparaissent dans `outputs/` :
   - `outputs/resultats_smart27_fusionnes.json`
   - `outputs/comparaison_finale_smart27.md`
   - `outputs/graphs/fig1_ablation_group_size.png`
   - `outputs/graphs/fig2_calibration_E1.png`
   - `outputs/graphs/fig3_pareto_disque_dppl.png`
   - `outputs/graphs/fig4_heatmap_categories.png`

## Points essentiels à présenter

- **27 / 27 configurations réussies**, `0` échec, `0` alerte d'intégrité, temps GPU total : **7,26 h** (`435,4 min`).
- **4 gagnants internes retenus** pour l'Étape C (Test gelé) :
  - **E1** (`gptq_b4_da0_sym1_c192_gs32`) : `+1,31 %`, `5,958 Go`, **seule gagnante compatible Marlin (L4)** → **choix #1 prod vLLM**.
  - **E4** (`gptq_b4_da1_sym0_c192_gs32`) : `+0,92 %`, `5,958 Go`, meilleure PPL globale & `darija_arabizi` (`−0,4 %`).
  - **E3** (`gptq_b4_da0_sym0_c192_gs64`) : `+1,55 %`, `5,703 Go`, plus légère (`−0,255 Go`).
  - **E2** (`gptq_b4_da1_sym1_c192_gs32`) : `+1,21 %`, `5,958 Go`, `desc_act=True` (perd Marlin).
