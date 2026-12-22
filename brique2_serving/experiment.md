Pour une comparaison fiable, je recommande **un seul protocole en deux phases : balayage complet sur validation, puis évaluation finale des quatre gagnants sur un test tenu à l’écart**.

Ça permet de laisser chaque variante trouver ses propres réglages optimaux sans choisir ces réglages sur les données qui serviront à annoncer les résultats finaux.

## Protocole recommandé

### 1. Séparer les données avant les expériences

Prépare trois ensembles fixes, sans chevauchement :

- **Calibration** : utilisée par GPTQ pour quantifier.
- **Validation** : utilisée pour comparer les réglages et choisir le meilleur de chaque variante.
- **Test final** : utilisé une seule fois, après avoir figé les quatre modèles retenus.

Garde la même répartition pour les quatre variantes. Pour la PPL, calcule un résultat global et des résultats séparés pour le code, le français, l’arabe, la darija en alphabet arabe et la darija/arabizi en alphabet latin.

### 2. Tester toutes les combinaisons sur la validation

Teste la grille complète :

```text
4 combinaisons de desc_act/sym
× 3 tailles de calibration (128, 192, 256)
× 5 group_size (-1, 256, 128, 64, 32)
= 60 quantifications
```

Pour chaque quantification, mesure la PPL sur les corpus de **validation**, la mémoire du modèle et sa compatibilité avec vLLM. Les exemples de calibration doivent rester imbriqués et identiques entre variantes pour chaque taille. Chaque candidat doit repartir du modèle source original FP16.

### 3. Choisir un gagnant interne pour chaque variante

Définis la règle avant de regarder les résultats. Par exemple :

1. Écarter les candidats incompatibles avec vLLM.
2. Écarter ceux qui dépassent un seuil fixé de dégradation de PPL par rapport à FP16.
3. Parmi les candidats restants, retenir celui qui offre le meilleur compromis mémoire/perplexité.

Le seuil et la façon de départager les candidats doivent être écrits dans la configuration ou le rapport. Cela donne **un réglage optimal et un modèle final par combinaison `desc_act`/`sym`**.

### 4. Évaluer les quatre modèles retenus sur le test final

Une fois les réglages figés, mesure les quatre modèles finaux et FP16 sur le même jeu de test :

- PPL globale et par catégorie;
- pass@1, si tu as des tâches de code avec des tests exécutables;
- pass@k seulement si tu génères plusieurs solutions par tâche;
- VRAM/RAM, latence et débit pour Batch=1 et Batch=30.

Pour un taux de réussite `p` sur `n` tâches, rapporte l’erreur-type `sqrt(p(1-p)/n)` et un intervalle de confiance. Le jeu pass@1/pass@k doit contenir des problèmes et leurs tests de correction; des questions sans vérification automatique ne suffisent pas.

Ce protocole répond à la question pratique : **quel est le meilleur modèle final que chaque combinaison peut produire ?** La grille complète permet aussi de voir comment `desc_act` et `sym` se comportent selon les tailles de calibration et `group_size`, même si les quatre modèles finaux ont été optimisés séparément.

Voici une version courte à ajouter à ta prompt :

```text
Utilise un seul protocole de comparaison avec séparation stricte calibration,
validation et test final.

Teste la grille complète de 60 configurations :
4 combinaisons desc_act/sym × 3 tailles de calibration (128, 192, 256)
× 5 group_size (-1, 256, 128, 64, 32).

Toutes les variantes doivent employer les mêmes splits de calibration,
validation et test, ainsi que la même graine. Chaque essai GPTQ doit repartir
du modèle source FP16. Mesure sur validation la PPL par catégorie, la mémoire
et la compatibilité vLLM pour chaque configuration.

Avant de lancer les expériences, fixe une règle de sélection : compatibilité
vLLM obligatoire, seuil maximal de dégradation de PPL, puis critère explicite
pour départager les candidats admissibles. Sélectionne un réglage optimal
indépendant pour chacune des quatre combinaisons desc_act/sym. Sauvegarde un
checkpoint final et les métadonnées de chaque gagnant interne.

Après sélection et gel des quatre checkpoints, évalue-les tous une seule fois
sur le même jeu de test final, ainsi que le modèle FP16. Mesure PPL globale et
par catégorie, VRAM/RAM, latence et débit batch 1/30. Ajoute pass@1/pass@k
uniquement avec des tâches de code accompagnées de tests exécutables.

Rapporte les résultats complets des 60 configurations et les métriques finales
des quatre checkpoints. Ne choisis pas le gagnant global parmi les quatre
variantes : laisse cette décision à l’utilisateur.
```

La limite à accepter est le coût : **60 quantifications**, puis les évaluations finales. C’est le prix de cette comparaison complète; il faudra donc vérifier que la session GPU et l’espace disque permettent de la mener sans perdre les résultats.

Il faut demander de **sauvegarder chaque résultat au fur et à mesure de l’expérience**, pas seulement d’écrire le bilan à la fin. Ainsi, si une session GPU s’interrompt, les mesures déjà terminées restent disponibles.

Je recommande :

- **JSON comme archive complète**, avec les 60 configurations, leurs paramètres, leurs métriques, leur statut et les erreurs éventuelles.
- **Markdown comme rapport lisible**, avec les tableaux de résultats, les quatre réglages retenus et les métriques finales.
- Une sauvegarde incrémentale après chaque configuration terminée.
- Des checkpoints temporaires supprimables après mesure, mais jamais les résultats associés.
- Un fichier d’état permettant de reprendre les configurations non terminées.

Tu peux ajouter ceci à ta prompt :

```text
## Sauvegarde et reprise des expériences

Ne conserve pas les résultats uniquement en mémoire et n’attends pas la fin des
60 quantifications pour les écrire.

Après chaque configuration entièrement évaluée, ajoute immédiatement son
résultat à un fichier JSON de résultats intermédiaires. Écris le fichier de
façon sûre (écriture temporaire puis remplacement du fichier principal) pour
réduire le risque de perdre ou corrompre les résultats si la session GPU s’arrête.

Pour chaque configuration, sauvegarde au minimum :

- son identifiant unique;
- `desc_act`, `sym`, taille de calibration, `group_size` et graine;
- le modèle source et les chemins des données utilisées;
- PPL globale et PPL par catégorie;
- VRAM, taille disque et durée de quantification/évaluation;
- compatibilité vLLM/Marlin;
- statut (`terminé`, `échec` ou `en attente`);
- message d’erreur, le cas échéant;
- chemin du checkpoint s’il est conservé.

Au démarrage, le pipeline doit lire le fichier JSON existant et ignorer les
configurations déjà terminées avec les mêmes paramètres. Il doit reprendre les
configurations en attente ou échouées selon une option explicite, sans effacer
les résultats réussis précédemment.

Créer au minimum :

- `resultats_experiences.json` : journal complet et cumulatif des expériences;
- `bilan_experiences.md` : rapport lisible des 60 configurations, des quatre
  réglages retenus et des métriques finales sur le jeu de test.

Mettre à jour le rapport Markdown après chaque configuration terminée ou, au
minimum, après chaque phase complète. À la fin, vérifier que le JSON contient
toutes les configurations attendues et que le Markdown correspond aux données
du JSON.

Les résultats de mesure doivent être conservés même lorsque les checkpoints
temporaires sont supprimés. Ne pas écraser les fichiers d’un run différent :
utiliser un identifiant de run ou un horodatage dans le dossier de sortie, et
indiquer cet identifiant dans les rapports.
```

Comme ça, les checkpoints temporaires peuvent être nettoyés pour libérer l’espace, tandis que les **mesures et bilans restent persistants et reprenables**.
