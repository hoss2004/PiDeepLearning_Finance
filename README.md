# PiDeepLearning_Finance — InvestIQ (DevQuant)

**Améliorer la qualité et la sécurité des décisions des investisseurs particuliers à la Bourse de Tunis (BVMT).**

Branche de **Houssem Chelbi** : chaîne de données de marché, prévision des dividendes (module 6),
diversification du portefeuille (module 7), assistant RAG, et l'interface web InvestIQ qui relie le tout.

## Contenu

| Dossier | Contenu |
|---|---|
| [`notebooks/`](notebooks) | Les notebooks Kaggle du projet, avec leurs sorties |
| [`site/`](site) | **InvestIQ**, le site web : recherche d'une action, prévision du dividende sur 1 à 5 ans, portefeuille, assistant |
| [`demo/`](demo) | Démo Streamlit en 3 onglets, et `moteur.py`, le moteur partagé avec le site |
| [`api_kaggle/`](api_kaggle) | Petite API (FastAPI) pour consulter les notebooks d'un compte Kaggle |
| `telecharger_donnees.py` | Copie en local les sorties des notebooks (datasets Kaggle), facultatif |

## Les notebooks, dans l'ordre de la chaîne

| Notebook | Module | Rôle |
|---|---|---|
| `01_extraction_volumes_ocr` | 1 | Extraire par OCR les volumes et cours des bulletins de la BVMT |
| `02_nettoyage_panel_marche` | 2 | Nettoyer et construire le panel de marché 2025 (cours, liquidité) |
| `06a_collecte_documents_cmf` | 6 | Collecter les bulletins officiels du CMF |
| `06b_etats_financiers_tatr` | 6 | Lire les états financiers avec Table Transformer (TATR) |
| `06c_dividende_llm_rag` | 6 | Retrouver le dividende voté par chaque assemblée (embeddings e5 + FAISS + Qwen2.5-3B) |
| `06cd_dividende_rag_et_modeles` | 6 | 06c puis 06d : prédire le dividende, 6 modèles comparés, modèle retenu enregistré |
| `07_portefeuille` | 7 | Markowitz, Black-Litterman, LSTM, lecture d'un relevé par PaddleOCR |
| `07b_portefeuille_llm_rag` | 7 + 9 | **LLM + RAG dans le portefeuille** : comprendre la demande, expliquer avec vérification des chiffres, veille des risques prouvée par citation — avec les traces de test |

## L'architecture en images

### Module 6 — prévoir le dividende de l'an prochain

![Architecture du dividende](notebooks/06_architecture_dividende.png)

### Module 7 — construire un portefeuille diversifié

![Architecture du portefeuille](notebooks/07_architecture_portefeuille.png)

### 07b en bref : « le LLM extrait, les règles décident »

Le LLM (Qwen2.5-3B) ne choisit **aucun** poids : Black-Litterman calcule. Le LLM comprend la demande
(« 50 000 DT, prudent, pas de banques »), explique le portefeuille à partir des vrais chiffres, et repère les
événements dans les bulletins du CMF. Des règles ancrent chaque sortie dans le texte :

| Mesure (notebook 07b) | LLM seul | LLM + règles |
|---|---|---|
| Demandes entièrement comprises, sur 10 demandes jamais vues | 60 % | 70 % |
| Alertes de veille | niveau choisi par le LLM | niveau déduit de l'événement, seulement si la phrase citée existe et le prouve |
| Explications | — | chaque nombre comparé aux chiffres du calcul (fidélité 100 %) |

Résultats de l'exécution sur Kaggle (GPU T4) ; le détail est dans [`notebooks/07b_traces_kaggle/`](notebooks/07b_traces_kaggle).
Limite documentée : le contrôle vérifie qu'un nombre existe, pas qu'il est bien employé ; les explications restent
à relire.

Le schéma détaillé du 07b :

![Architecture détaillée du 07b](notebooks/07b_architecture.png)

Les notebooks sont aussi publics sur Kaggle (compte `houssemchelbi`).

## Lancer le site InvestIQ

```bash
python -m pip install -r demo/requirements-demo.txt
python telecharger_donnees.py          # données produites par les notebooks (compte Kaggle requis)
python -m uvicorn serveur:app --app-dir site --port 8600
```

Puis ouvrir http://127.0.0.1:8600. L'assistant a besoin d'[Ollama](https://ollama.com) avec un modèle Qwen
(par exemple `ollama pull qwen2.5:3b`). Le reste fonctionne sans lui.

La démo Streamlit : `python -m streamlit run demo/app.py`.

## Données

Les données ne sont pas dans ce dépôt : elles sont **produites par les notebooks** sur Kaggle et enregistrées
comme datasets (`dividende-final`, `bvmt-06c-dividende-rag`, `clean-data`). Pour faire tourner le site sur un PC,
`telecharger_donnees.py` les copie dans `data/` au lieu de relancer toute la chaîne (≈ 1 h 30 de GPU pour l'étape LLM).

## Modèles utilisés par le site

- **Prévision du dividende** : Gradient boosting (scikit-learn 1.6.1) retenu au 06d, appris sur 246 exemples
  (2016–2025). Au-delà d'un an, la prévision est enchaînée année après année, et la fourchette vient de
  400 trajectoires simulées.
- **Portefeuille** : Black-Litterman et optimisation moyenne-variance (07), covariance Ledoit-Wolf.
- **Assistant** : embeddings `intfloat/multilingual-e5-small` sur 33 637 extraits du CMF, réponse par Qwen (Ollama).

## Résultats honnêtes (contrôle du 06d)

Chaque année, le modèle apprend uniquement sur les années précédentes, puis prévoit l'année suivante :
tendance juste dans **51 %** des cas ; erreur moyenne **0,43 DT** sur le dividende, contre **0,39 DT** pour la
règle « comme l'an dernier ». Réduire cet écart est l'objectif suivant du module 6.

> InvestIQ informe, il ne conseille pas : la décision d'investir appartient à l'investisseur.
