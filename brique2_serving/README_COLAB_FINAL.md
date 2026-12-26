# Pack Colab (v2 Complète) — Expérience Finale GPTQ sur le vrai `moteur_darija/` (Brique 2)

Ce pack contient **tout le nécessaire** pour exécuter sur Google Colab la quantification GPTQ INT4 des **4 configurations retenues** (`E1`, `E2`, `E3`, `E4`) sur le vrai modèle étendu de la Brique 1 (`moteur_darija/`), **sauvegarder les 4 modèles quantifiés sur Google Drive**, et produire une évaluation complète face au Ground Truth (`moteur_darija/` original 16 bits) : **Δ PPL**, **BPB**, **`pass@1` (40 tâches)**, **IC Wilson 95 %**, **test de McNemar**, typologie d'erreurs, 4 graphiques et rapport `.md` complet.

## Contenu du pack

- `colab_quantification_finale_moteur_darija.ipynb` — **Notebook principal (v2, 11 cellules) à ouvrir dans Google Colab**
- `rapport_experience_finale_moteur_darija.pdf` — **Guide étape par étape (3 pages)** expliquant toute la démarche, chaque métrique et le mode d'emploi Colab
- `brique1_nlp/` — Prétraitement Darija (`preprocess.py`, `darija_norm.py`, `texte.py`, `lexique_protege.txt`), `reglages.json` et rapports B1
- `brique2_serving/` — Modules Python Brique 2 + splits figés anti-fuite SHA-256 (`calibration_datasets_gptq/` et `eval_datasets_gptq/` incluant `validation_ppl.json`, `test_ppl.json`, `test_pass_at_1.jsonl`, `bench_prompts_30.json`)
- `shared/` — Configuration partagée

## Mode d'emploi rapide sur Google Colab (5 étapes)

1. **Source du modèle final B1 (`moteur_darija/`, validé `ADOPTE = true`)** :
   - **Automatique (sans rien configurer)** : le notebook détecte le raccourci Google Drive `Mon Drive / iliacode / moteur_darija`, et **s'il n'est pas trouvé**, il télécharge automatiquement le modèle officiel public depuis Hugging Face (`wessal22/iliacode-moteur-darija`) dans `/content/moteur_darija_hf` !
   - *(Optionnel pour accélérer le démarrage : ouvrir le lien Drive final B1 `iliacode` → Organiser → Ajouter un raccourci → Mon Drive.)*

2. **Déposer ce pack v2 dans Google Drive (ou Colab)** :
   - Uploader `pack_colab_final_moteur_darija.zip` à la racine de **Mon Drive** (ou dans `/content` de Colab).
   - Ouvrir `colab_quantification_finale_moteur_darija.ipynb` dans Google Colab.

3. **Activer le GPU L4 dans Colab** :
   - Menu **Exécution → Modifier le type d'exécution → GPU L4** *(durée estimée complète pour Ground Truth 16 bits + E1–E4 + `pass@1` : **~1 h 15 à 1 h 45** sur L4 ; compatible A100 ou T4)*.

4. **Lancer l'exécution complète** :
   - Cliquer sur **Exécution → Tout exécuter** et autoriser l'accès Google Drive.
   - La **Cellule 10 (Diagnostic optionnel `pass@k`)** est désactivée par défaut (`LANCER_DIAGNOSTIC_PASS_AT_K = False`) et se saute automatiquement.
   - **Sécurité anti-coupure** : chaque modèle quantifié (~5,7–6,0 Go) et tous les rapports (`.md`, `.json`, `.txt`) sont sauvegardés dans **`Mon Drive / B2_Quantification_Finale_Moteur_Darija/`** immédiatement après chaque configuration. En cas de coupure Colab, il suffit de relancer *Tout exécuter* : le notebook reprend sans rien recalculer.

5. **Inspecter les résultats et choisir ensemble le modèle final** :
   - Attendre le message final `SAUVEGARDE GOOGLE DRIVE VERIFIEE AVEC SUCCES (4 MODELES + RAPPORTS COMPLETS) !` puis patienter ~15 secondes.
   - Consulter `rapport_final_moteur_darija.md` et les 4 graphiques dans Colab ou Drive.
   - *(Optionnel)* Si vous voulez diagnostiquer les tâches échouées en `pass@1` (problème de décodage vs lacune Brique 1), passez `LANCER_DIAGNOSTIC_PASS_AT_K = True` dans la Cellule 10, choisissez `DIAG_CIBLE` (`"baseline_16bits"` ou `"E1"`..`"E4"`) et exécutez uniquement cette cellule.

## Arborescence générée dans Google Drive (`Mon Drive / B2_Quantification_Finale_Moteur_Darija/`)

- `rapport_final_moteur_darija.md` (rapport Markdown global complet : 8 sections)
- `resultats_finale_4configs.json` (archive exhaustive des mesures & détails des 40 tâches)
- `resume_resultats.txt` (synthèse texte compacte)
- `synthese_decision_equipe.json` & `manifest_sauvegarde_drive.json`
- `graphs/` (`fig1..fig4_*.png`)
- `modeles_quantifies/` :
  - `E1_gptq_b4_da0_sym1_c192_gs32/`
  - `E2_gptq_b4_da1_sym1_c192_gs32/`
  - `E3_gptq_b4_da0_sym0_c192_gs64/`
  - `E4_gptq_b4_da1_sym0_c192_gs32/`
