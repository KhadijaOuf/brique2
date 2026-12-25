# Pack Colab — Expérience Finale GPTQ sur le vrai `moteur_darija/` (Brique 2)

Ce pack contient **tout le nécessaire** pour lancer sur Google Colab la quantification GPTQ INT4 des **4 configurations retenues** (`E1`, `E2`, `E3`, `E4`) sur le vrai modèle étendu de la Brique 1 (`moteur_darija/`), comparer les résultats et conserver **une seule quantification finale** sauvegardée dans Google Drive.

## Contenu du pack

- `colab_quantification_finale_moteur_darija.ipynb` — **Notebook principal à ouvrir dans Google Colab**
- `rapport_experience_finale_moteur_darija.pdf` — Résumé complet (2 pages) de nos acquis et du protocole final
- `brique1_nlp/` — Prétraitement Darija (`preprocess.py`, `darija_norm.py`, `texte.py`, `lexique_protege.txt`), `reglages.json` et rapports B1
- `brique2_serving/` — Modules Python Brique 2 + splits figés anti-fuite (`calibration_datasets_gptq/` et `eval_datasets_gptq/`)
- `shared/` — Configuration partagée

## Mode d'emploi rapide sur Google Colab (4 étapes)

1. **Ajouter le raccourci du modèle B1 dans votre Google Drive (une seule fois)** :
   - Ouvrir le lien Google Drive transmis par la Brique 1 (`B1_9270c4e_bc650cecf18e`).
   - Cliquer sur le nom du dossier en haut → **Organiser → Ajouter un raccourci** → choisir **Mon Drive**.
   - *(Cela évite de devoir télécharger les 14,2 Go de `model.safetensors` sur votre PC !)*

2. **Déposer ce pack dans Google Drive (ou Colab)** :
   - Uploader `pack_colab_final_moteur_darija.zip` à la racine de **Mon Drive** (ou directement dans le panneau Fichiers `/content` de Colab).
   - Ouvrir `colab_quantification_finale_moteur_darija.ipynb` dans Google Colab.

3. **Activer le GPU dans Colab** :
   - Menu **Exécution → Modifier le type d'exécution → GPU L4** *(recommandé : ~45 à 75 min pour les 4 configs ; compatible A100 ou T4)*.

4. **Lancer et récupérer les résultats** :
   - Cliquer sur **Exécution → Tout exécuter** et autoriser l'accès Google Drive.
   - **Sécurité anti-coupure** : chaque configuration terminée est sauvegardée immédiatement dans **`Mon Drive / B2_Quantification_Finale_Moteur_Darija/`** (`.json`, `.md`, `.txt`). Si Colab coupe en cours de route, il suffit de relancer *Tout exécuter* : le notebook reprend là où il s'est arrêté.
   - À la fin, attendre ~15 secondes après le message `SAUVEGARDE GOOGLE DRIVE VERIFIEE AVEC SUCCES !` avant de fermer l'onglet.

## Où trouver les résultats finaux sur Google Drive ?

Dans **`Mon Drive / B2_Quantification_Finale_Moteur_Darija/`** :
- `rapport_final_moteur_darija.md` (rapport Markdown complet)
- `resultats_finale_4configs.json` (toutes les mesures détaillées)
- `resume_resultats.txt` (résumé texte brut)
- `selection_finale.json` & `manifest_sauvegarde_drive.json`
- `graphs/` (`fig1..fig3_*.png`)
- `moteur_darija_gptq_final/` (**le seul modèle quantifié final retenu**, prêt pour vLLM)
