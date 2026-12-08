# InvestIQ — site web

Interface du projet InvestIQ : rechercher une action de la BVMT, voir son dividende prévu sur 1 à 5 ans
avec une fourchette, lire le signal et ses raisons, construire un portefeuille et interroger l'assistant.

## Lancer

1. Démarrer **Ollama** (pour l'assistant).
2. Depuis le dossier `pi_finance` :

```powershell
python site/manage.py runserver 8600 --noreload
```

3. Ouvrir http://127.0.0.1:8600 (l'assistant est prêt environ 1 minute après le démarrage).

`--noreload` évite de recharger les modèles à chaque modification d'un fichier ; sans cette option, Django
redémarre le site dès qu'un fichier `.py` change (pratique en développement, plus lent).

## Structure Django

| Fichier | Rôle |
|---|---|
| `manage.py` | Commandes Django (`runserver`, `check`…). |
| `investiq_site/settings.py` | Réglages : application `investiq`, gabarits (les pages `*.html` de `site/`), pas de base de données. |
| `investiq_site/urls.py`, `wsgi.py`, `asgi.py` | Point d'entrée des URL et des serveurs WSGI / ASGI. |
| `investiq/apps.py` | `ready()` : charge les modèles au démarrage (prévision, marché, liquidité, RAG, Qwen). |
| `investiq/urls.py` | Assemble les URL de tous les modules, les fichiers `static/` et les pages. |
| `investiq/http.py` | `Routeur` : chaque module déclare `@router.get("/api/…")` ; la fonction devient une vue Django (lecture et contrôle des paramètres, réponse JSON, erreurs `{"detail": …}`). |
| `serveur.py`, `*_router.py` | Les vues de chaque module (dividendes, portefeuille, marché, macro, liquidité, actionnariat, documents, risque, hub / assistant). |

Les réponses en flux (assistant, explication du portefeuille, veille) sont des `StreamingHttpResponse` NDJSON ;
les PDF et graphiques sont des `FileResponse`. Le site n'utilise ni comptes ni base de données :
`python site/manage.py check` doit répondre « no issues ».

## Les pages

| Page | Adresse | Contenu | État |
|---|---|---|---|
| Accueil | `/` | le constat (chiffres de la phase d'investigation), les 9 modules, les prévisions en direct, le chemin en 4 gestes, la méthode | — |
| Dividendes | `/dividendes` | recherche, fiche action (prévision 1 à 5 ans, fourchette, scénario, sources), suggestions, opportunités | en ligne |
| Portefeuille | `/portefeuille` | ① décrire (LLM) ② calculer (Black-Litterman) ③ comprendre (explication vérifiée, veille des risques) ④ décider (retirer des actions, recalculer, investir ou non) | en ligne |
| Marché | `/marche` | TUNINDEX et chaque action en bougies (TradingView Lightweight Charts), jour ou semaine, MM 20 / MM 50, volumes, plus haut / plus bas sur 1 an, volatilité, liquidité, dividende prévu. Données : `python telecharger_trading.py` les copie dans `data/trading/` | en ligne |
| Rapports | `/documents` | déposer le PDF d'indicateurs trimestriels d'une société : chiffres clés, explication en langage simple, tableau complet (CSV), page annotée par le modèle | en ligne |
| Actionnariat | `/actionnariat` | qui détient qui (13 567 entités, 53 073 liens datés et sourcés), chemins entre deux sociétés, prévision de contagion, chocs de cours et leur cause, assistant RAG à outils | en ligne |
| Assistant | `/assistant` | RAG sur 33 637 extraits du CMF + Qwen local, sources à côté | en ligne, français |
| Modules | `/module/1` à `/module/9` | objectif, modèles prévus, avancement, liens entre modules; estimation des délais de vente pour le module 2 | en développement |

La sélection d'actions (« Ajouter au portefeuille ») est gardée dans le navigateur et suit l'utilisateur d'une page à
l'autre. « J'investis » télécharge un ordre d'achat en CSV : InvestIQ ne passe aucun ordre.

Fichiers : une page HTML par écran, et dans `static/` le design commun (`iq.css`), le code commun (`commun.js` :
en-tête, recherche, sélection, animations GSAP) et un script par page. Les animations respectent
`prefers-reduced-motion`.

## Module 2 — liquidité et risque de négociation

La page `/module/2` utilise les actions sélectionnées dans InvestIQ et le montant à vendre pour estimer les délais
et les chances de vente sous 1, 5 et 10 séances de Bourse. Le seuil de 5 %, 10 % ou 15 % limite la part du volume
quotidien que la simulation considère vendable. Le calcul fonctionne sans Ollama. Une analyse IA facultative,
structurée en français, est disponible avec Ollama local : le moteur calcule les chiffres et l'IA les met en
perspective avec la situation du marché.
Les endpoints sont `GET /api/liquidite/univers`,
`POST /api/liquidite/analyser` et `POST /api/liquidite/analyser/ia`.

Les quatre fichiers de `site/liquidite_data/` sont nécessaires au module. Ils sont inclus dans le projet pour
que l'installation locale puisse fonctionner sans chemin externe. Pour lancer les tests ciblés depuis la racine :

```powershell
python -m unittest discover -s site -p "test_*.py"
```

Le modèle embarqué est daté du 27 octobre 2026 et couvre 71 actions. Les résultats sont des estimations,
pas des garanties d'exécution ou des conseils d'investissement. L'analyse IA utilise par défaut le modèle
local `gemma3:4b`; il peut être remplacé avec la variable d'environnement `OLLAMA_MODEL`.

## Module 3 — contagion par l'actionnariat

Ce module vient de l'app Django `bourse_web/ownership` (branche Amine), intégrée au projet Django du site : le moteur
(`site/ownership/engine/`, Python pur) est repris tel quel ; les vues, modèles et templates Django sont remplacés par
`site/ownership_router.py` (routes JSON sous `/api/actionnariat/…`) et la page `actionnariat.html`
(+ `static/actionnariat.js`). Les conversations de l'assistant, autrefois en base Django, sont des fichiers JSON dans
`data/ownership_conversations/`.

- **Données** : le dossier `data/ownership/` (graphe, cours, chocs, contagion ; environ 86 Mo), dans la branche Amine
  sous `bourse_web/data/ownership/` : `python telecharger_actionnariat.py` les copie dans `data/ownership/`
  (ajoutez `--documents` pour l'index plein texte). Autre emplacement possible avec la variable `OWNERSHIP_DATA_DIR`.
  L'index plein texte `data/ownership/ask/docs.sqlite` (135 Mo, Git LFS) est facultatif : sans lui, l'assistant
  répond à partir du graphe sans chercher dans le texte des documents.
- **Assistant** : profil `gpu` (Ollama local, modèle `ASK_MODEL`, par défaut `qwen3.5:4b`), `cloud` (clé gratuite
  `GROQ_API_KEY` dans `.env`) ou `none` (sans IA, par mots-clés). Par défaut : `gpu` si Ollama répond.
- **Collecteur hebdomadaire** (`site/ownership/collector/`) : copié pour garder le code d'Amine, mais la commande
  Django `ownership_update` n'est pas portée ; il tourne sous Linux sur le serveur qui met les données à jour.
- Bibliothèque en plus : `rapidfuzz` (noms tapés avec des fautes).

Routes : `etat`, `recherche?q=`, `societes`, `entite?id=`, `entite/liens`, `entite/cours`, `entite/registre`,
`connexions?a=&b=`, `paires`, `chocs`, `prevision?company=&shock=`, `exposition?company=`, `documents?q=`,
`conversations` (GET, POST), `conversations/{id}` (GET, POST), `conversations/{id}/pdf`.

## Prévision sur plusieurs années

Le modèle prévoit l'année suivante. Pour 2 à 5 ans, la prévision est enchaînée : le dividende prévu devient le
« dividende précédent » de l'année d'après. La fourchette (8 cas sur 10) vient de 400 trajectoires simulées :
chaque année, la tendance est tirée selon les probabilités du modèle, puis l'ampleur selon les variations réellement
observées pour cette tendance entre 2016 et 2025 (5 % extrêmes écartés). Les comptes futurs sont supposés
« comme le dernier exercice » ; le curseur « croissance du bénéfice » permet de tester un autre scénario.

## Module 1 — lire les rapports trimestriels (Disclosure Reader)

La page `/documents` lit le PDF d'indicateurs trimestriels d'une société cotée avec un modèle LayoutLMv3
(`module1_disclosure/`). Le modèle (environ 480 Mo) est sur Hugging Face : `python telecharger_disclosure.py`
le copie dans `module1_disclosure/modele_disclosure_reader/` (autre emplacement : variable `DISCLOSURE_MODELE`).
Il se charge au premier PDF analysé. L'explication est calculée sans IA générative ; avec `LLM_API_KEY`
(Gemini par défaut, ou toute API au format OpenAI), un LLM la rédige et chaque nombre de son texte est vérifié.

Routes : `GET /api/documents/etat`, `POST /api/documents/analyser` (formulaire : `fichier` PDF, `page`, 0 = automatique).
Détails : `module1_disclosure/README.md`.
