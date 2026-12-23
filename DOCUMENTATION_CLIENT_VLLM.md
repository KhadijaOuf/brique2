# Documentation détaillée — client vLLM

Ce document explique le fonctionnement de `brique2_serving/client_vllm.py`, les tests de `brique2_serving/tests/test_client_vllm.py` et le notebook `brique2_serving/launch_vllm.ipynb`.

Il s’agit d’une documentation uniquement : elle ne modifie pas ces trois fichiers et ne lance ni notebook, ni serveur, ni test.

## 1. À quoi sert `client_vllm.py` ?

Le module fournit une interface Python commune pour appeler le serveur vLLM à travers son API HTTP compatible OpenAI. Les autres modules peuvent importer `formulaire` pour préparer une requête ou `demander` pour l’envoyer.

Le parcours standard est :

```text
messages + type de demande
          │
          ▼
formulaire() : payload JSON et paramètres de génération
          │
          ▼
demander() : URL + authentification + requête HTTP
       ┌──┴──┐
       │     │
   réponse   streaming SSE
   complète  par fragments
```

Le client ne démarre pas le serveur. Le notebook `launch_vllm.ipynb` s’en charge.

## 2. Valeurs et exceptions du module

### `REGLAGES_DEFAUT`

Contient les paramètres utilisés si le fichier de réglages n’est pas disponible ou ne fournit pas une valeur :

| Type de demande | Température | `top_p` | Maximum de tokens |
| --------------- | ----------: | ------: | ----------------: |
| `fonction`      |         0,2 |    0,95 |               768 |
| `tests`         |         0,6 |    0,95 |               768 |
| `explication`   |         0,7 |    0,90 |               768 |
| `agent_outil`   |         0,1 |    0,95 |               512 |

### `DEFAULT_MODEL_NAME`

Le nom du modèle servi vient de la variable d’environnement `ILIACODE_SERVED_MODEL`. Si elle n’existe pas, le nom par défaut est `moteur_darija_gptq`. Le notebook configure lui-même le nom servi au lancement de vLLM.

### `VLLMAuthError`

Exception levée par les méthodes du client lorsqu’elles détectent HTTP 401, ce qui correspond généralement à une clé absente ou refusée.

### `VLLMRequestError`

Exception destinée aux autres erreurs HTTP et aux réponses qui ne respectent pas le format attendu par le client.

## 3. Fonctions de `client_vllm.py`

### `charger_reglages(reglages_path=None)`

Charge les réglages du fichier `brique1_nlp/reglages.json` ou d’un chemin fourni explicitement.

Étapes :

1. Choisit le chemin passé en argument ou `shared.config.REGLAGES_PATH`.
2. Copie les profils de `REGLAGES_DEFAUT` dans un nouveau dictionnaire.
3. Si le fichier existe, le lit en UTF-8 et parse le JSON.
4. Pour les quatre types connus, fusionne l’entrée JSON si c’est un dictionnaire contenant `temperature`. Les autres clés présentes, par exemple `top_p` et `max_tokens`, sont aussi fusionnées.
5. Si le fichier est absent, illisible ou JSON invalide, garde les valeurs par défaut.
6. Renvoie le dictionnaire final.

Exemple conceptuel : si le JSON définit une température différente pour `fonction`, cette température remplace le défaut; si `agent_outil` manque, son profil par défaut reste disponible.

### `formulaire(messages, type_demande="explication", schema_json=None, ...)`

Construit le dictionnaire JSON envoyé à `/v1/chat/completions`. Il ne fait aucun appel réseau.

Arguments principaux :

- `messages` : liste de messages au format `{role, content}`;
- `type_demande` : profil de réglages à utiliser;
- `schema_json` : schéma JSON optionnel pour contraindre la réponse;
- `model`, `max_tokens`, `temperature`, `top_p` : valeurs facultatives qui remplacent les réglages du profil;
- `stream` : demande une réponse SSE lorsque vrai;
- `schema_name` : nom associé au JSON Schema.

Étapes :

1. Refuse une liste de messages vide avec `ValueError`.
2. Charge les réglages et vérifie que `type_demande` est connu.
3. Construit le payload avec le nom du modèle, une copie de chaque message, température, `top_p`, maximum de tokens et option `stream`.
4. Si `schema_json` est fourni, ajoute `response_format` au format JSON Schema utilisé par l’implémentation actuelle.
5. Renvoie le dictionnaire.

Extrait simplifié :

```python
payload = {
    "model": model or DEFAULT_MODEL_NAME,
    "messages": [dict(m) for m in messages],
    "temperature": temperature_du_profil,
    "top_p": top_p_du_profil,
    "max_tokens": maximum_du_profil,
    "stream": stream,
}
```

Quand un schéma est demandé, la structure ajoutée est :

```json
{
  "response_format": {
    "type": "json_schema",
    "json_schema": {
      "name": "iliacode_schema",
      "schema": { "type": "object" }
    }
  }
}
```

Le nom du test contient encore `guided_json`, mais le code actuel et ses assertions utilisent `response_format`.

### `_construire_headers(api_key)`

Construit les en-têtes HTTP :

1. Ajoute `Content-Type: application/json`.
2. Si `api_key` n’est pas vide, ajoute `Authorization: Bearer <clé>`.
3. Renvoie le dictionnaire d’en-têtes.

Une clé vide ne produit pas de header Authorization. Cela permet notamment au serveur de refuser la requête et au test 401 de vérifier ce comportement.

### `_normaliser_url_chat(url_vllm)`

Normalise les formes d’URL courantes vers l’endpoint de chat :

| URL fournie                           | Endpoint construit                    |
| ------------------------------------- | ------------------------------------- |
| `https://serveur/v1`                  | `https://serveur/v1/chat/completions` |
| `https://serveur`                     | `https://serveur/v1/chat/completions` |
| `https://serveur/v1/chat/completions` | conservée telle quelle                |

La fonction retire d’abord les slashs finaux.

### `_streamer_sse(endpoint, payload, headers, timeout, client=None)`

Lit une réponse Server-Sent Events et renvoie les fragments de texte au fur et à mesure.

Étapes :

1. Réutilise le client HTTP passé en argument ou crée un client `httpx.Client` avec le timeout indiqué.
2. Ouvre une requête POST en mode streaming.
3. Convertit une réponse HTTP 401 en `VLLMAuthError`.
4. Convertit les autres statuts HTTP d’erreur en `VLLMRequestError`, avec le corps de réponse dans le message.
5. Parcourt les lignes reçues. Ignore les lignes vides et celles qui ne commencent pas par `data:`.
6. S’arrête lorsque la donnée vaut `[DONE]`.
7. Parse chaque événement JSON valide, lit `choices[0].delta.content` et yield le fragment s’il existe.
8. Dans `finally`, ferme le client uniquement si cette fonction l’a créé.

### `demander(messages, ..., stream=False, ...)`

Fonction principale du module. Elle utilise les fonctions précédentes pour construire et transmettre la requête.

Étapes communes :

1. Choisit `url_vllm` et `api_key` passés en argument ou utilise `shared.config.URL_COLAB_VLLM` et `shared.config.CLE_ILIACODE`.
2. Normalise l’URL via `_normaliser_url_chat`.
3. Construit le payload via `formulaire`.
4. Construit les headers via `_construire_headers`.

En mode streaming : retourne l’itérateur fourni par `_streamer_sse`. La réponse est consommée par l’appelant au fil de l’itération.

En mode normal :

1. Utilise le client HTTP fourni ou en crée un.
2. Envoie le POST.
3. Ferme son client s’il en est propriétaire.
4. Convertit HTTP 401 et les autres erreurs HTTP en exceptions dédiées.
5. Parse la réponse JSON et vérifie la présence d’au moins un élément `choices`.
6. Retourne `choices[0].message.content` sous forme de chaîne.

### `verifier_sante_vllm(url_vllm=None, api_key=None, timeout=10.0)`

Appelle l’endpoint `/v1/models` avec authentification. Cette méthode vérifie que le serveur est joignable et que la clé est acceptée. Elle lève `VLLMAuthError` sur 401, appelle `raise_for_status()` pour les autres erreurs et renvoie le JSON en cas de succès.

### `verifier_refus_sans_cle(url_vllm=None, timeout=10.0)`

Appelle `/v1/models` sans clé et retourne simplement `True` si le statut est 401, sinon `False`. Elle sert à vérifier que le serveur exige bien une authentification.

## 4. Tests de `tests/test_client_vllm.py`

Ce fichier contient cinq tests Pytest. Ils valident le comportement local du client sans contacter de serveur vLLM réel.

### `_creer_mock_client(cle_attendue=...)` — auxiliaire, pas un test

Fabrique un client `httpx` utilisant `MockTransport` :

1. Compare le header Authorization avec la clé attendue.
2. Si la clé ne correspond pas, renvoie une réponse simulée HTTP 401.
3. Si le payload a `stream=True`, renvoie deux événements SSE puis `data: [DONE]`.
4. Sinon, renvoie un JSON de réponse OpenAI simplifié, avec `choices` et `usage`.

Cela permet aux tests d’être reproductibles et indépendants d’un GPU, du réseau et d’un secret réel.

### `test_lecture_reglages_json_quatre_types`

**But :** vérifier la lecture des réglages et la fusion des valeurs.

Étapes :

1. Crée un `reglages.json` temporaire avec les quatre profils.
2. Appelle `charger_reglages` avec ce chemin.
3. Vérifie que les quatre clés sont présentes.
4. Vérifie quelques températures avec `pytest.approx`.

Le test ne touche pas au fichier de réglages réel du projet.

### `test_formulaire_format_et_guided_json`

**But :** vérifier les deux formes de payload principales.

Étapes :

1. Prépare un message utilisateur et un JSON Schema représentant un objet.
2. Appelle `formulaire` pour le type `fonction` et vérifie les messages, température, `top_p` et absence de contrainte JSON.
3. Appelle `formulaire` pour `agent_outil` avec le schéma.
4. Vérifie le profil de température et que le schema est transmis dans `response_format.json_schema.schema`.

Le paramètre `tmp_path` est présent dans la signature du test mais n’est pas utilisé dans son corps actuel.

### `test_formulaire_type_demande_inconnu`

**But :** s’assurer que le client ne construit pas silencieusement une requête avec un profil invalide.

Le test appelle `formulaire` avec le type `inconnu` et vérifie que la fonction lève `ValueError`.

### `test_demander_refus_401_sans_cle`

**But :** vérifier la conversion d’un refus HTTP en exception client.

Étapes :

1. Crée le client simulé avec une clé attendue.
2. Appelle `demander` avec `api_key=""`.
3. Le faux endpoint répond 401.
4. Le test vérifie que `demander` lève `VLLMAuthError`.

### `test_demander_authentifie_normal_et_streaming`

**But :** couvrir les deux modes d’appel authentifié.

1. Appelle `demander` avec une clé valide et `stream=False`; vérifie la chaîne complète retournée.
2. Appelle ensuite `demander` avec `stream=True`.
3. Consomme l’itérateur SSE et concatène ses fragments.
4. Vérifie que le texte final correspond aux deux fragments renvoyés par le mock.

## 5. Notebook `launch_vllm.ipynb`

Ce notebook Colab lance réellement vLLM et exécute des validations HTTP réelles sur le serveur local et via un tunnel. Il est différent des tests pytest simulés ci-dessus.

### Cellule 1 — GPU et dépendances

- Affiche les GPU avec `nvidia-smi`.
- Installe vLLM, httpx, python-dotenv et huggingface-hub.
- Télécharge `cloudflared`, le rend exécutable et affiche sa version.

### Cellules 2–3 — Markdown explicatif

Décrivent la configuration de secrets, le montage Drive optionnel et les paramètres d’optimisation système. Elles n’exécutent pas de requête modèle par elles-mêmes.

### Cellule 4 — Secrets Colab et mode Hugging Face

1. Définit une fonction qui lit une valeur depuis l’environnement ou les secrets Colab.
2. Lit `CLE_ILIACODE` et `HF_TOKEN`, puis les place dans l’environnement.
3. Détermine si le modèle GPTQ ou le modèle Qwen est déjà disponible localement.
4. Active le mode HF hors ligne si un modèle local est trouvé; sinon autorise le téléchargement.

Le notebook prévoit une valeur de développement par défaut pour `CLE_ILIACODE`; pour un usage réel, il faut configurer un secret adapté.

### Cellules 5 et 7 — Markdown

Expliquent le choix du modèle et le démarrage vLLM.

### Cellule 6 — Choix du modèle et paramètres GPU

1. Choisit le mode de lancement via `MODE_GPTQ_FINAL`.
2. Si vrai, configure le chemin GPTQ et active l’option LoRA; sinon choisit le modèle Qwen de base.
3. Inspecte le GPU avec PyTorch et choisit le dtype selon sa compute capability.
4. Fixe les paramètres vLLM comme longueur de contexte, utilisation mémoire, block size, nombre de séquences et port.
5. Affiche le résumé de configuration.

### Cellule 8 — Démarrage du serveur vLLM

1. Construit la commande `vllm serve` avec le nom servi, dtype, longueur de contexte, mémoire GPU, block size, parallélisme, prefix caching, adresse locale, port et clé API.
2. Ajoute `--quantization gptq` si le mode GPTQ est choisi.
3. Ajoute les options LoRA si elles sont activées et le chemin LoRA existe.
4. Masque la clé dans la commande imprimée.
5. Lance le processus en arrière-plan et écrit sa sortie dans `/content/vllm.log`.
6. Interroge `/health` jusqu’à disponibilité ou arrêt prématuré.

### Cellule 9 — Consultation du journal

Affiche les dernières lignes de `/content/vllm.log` pour aider à diagnostiquer un démarrage qui échoue.

### Cellule 11 — Tunnel Cloudflare

1. Lance `cloudflared tunnel` vers le serveur local.
2. Cherche une URL `trycloudflare.com` dans le journal.
3. Ajoute `/v1` et affiche la variable `URL_COLAB_VLLM` à copier dans `.env`.

### Cellule 13 — Tests de fumée sur le vrai serveur

Ces vérifications sont exécutées dans le notebook et diffèrent des tests unitaires de `test_client_vllm.py` :

1. GET `/v1/models` sans clé : attend HTTP 401.
2. GET `/v1/models` via l’URL publique avec Bearer : attend HTTP 200 et lit les identifiants de modèles.
3. POST `/v1/chat/completions` avec `response_format` JSON Schema : vérifie le statut puis parse le contenu généré comme JSON.
4. POST streaming : lit les événements SSE et assemble le contenu.

Ces tests utilisent directement `httpx`; ils n’importent pas `client_vllm.py`. Ils valident l’API vLLM déployée, pas spécifiquement le code de `demander`.

### Cellule 15 — Benchmark B=1 et B=30

Le notebook contient ses propres fonctions `run_one` et `run_bench` :

- `run_one` envoie une requête, mesure sa durée et calcule ms/token et tokens/s avec les données `usage` du serveur.
- `run_bench` fait un warm-up, une requête seule puis un lot parallèle; calcule débit total, débit moyen utilisateur et latence moyenne.
- Le résultat est sauvegardé sous `/content/bench_30req_colab_fp16.json` ou `..._gptq.json` selon le mode.

Le benchmark utilise `max_tokens=150` comme limite, mais la génération peut s’arrêter avant cette limite; il enregistre donc le nombre retourné par le serveur.

### Cellule 16 — Arrêt optionnel

Contient des lignes commentées pour terminer les processus du serveur et du tunnel. Il faut les décommenter volontairement en fin de session.

## 6. Différence entre les tests pytest et les tests notebook

| Aspect                   | `test_client_vllm.py`                | `launch_vllm.ipynb`                                                       |
| ------------------------ | ------------------------------------ | ------------------------------------------------------------------------- |
| Type                     | Tests unitaires                      | Tests de fumée et benchmark d’intégration                                 |
| Serveur                  | Faux transport `httpx.MockTransport` | Vrai processus vLLM local, puis tunnel pour une partie des appels         |
| But                      | Vérifier la logique du client Python | Vérifier le déploiement, l’authentification, JSON structuré, SSE et débit |
| Dépend de GPU / réseau   | Non                                  | Oui, GPU requis; réseau nécessaire au téléchargement et au tunnel         |
| Importe `client_vllm.py` | Oui                                  | Les cellules de validation utilisent directement `httpx`                  |

Pour exécuter les tests unitaires plus tard, la commande prévue est :

```bash
pytest brique2_serving/tests/test_client_vllm.py -v
```
