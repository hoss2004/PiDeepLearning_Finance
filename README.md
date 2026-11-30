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
| `02b_risque_liquidite` | 2 | Prédire un risque de baisse de liquidité |
| `02c_exploration_cotations` | 2 | Exploration des cotations (premiers essais) |
| `03a_avis_officiels_ocr` | 1 | Repérer les avis officiels et lire leurs pages par OCR |
| `06a_collecte_documents_cmf` | 6 | Collecter les bulletins officiels du CMF |
| `06b_etats_financiers_tatr` | 6 | Lire les états financiers avec Table Transformer (TATR) |
| `06c_dividende_llm_rag` | 6 | Retrouver le dividende voté par chaque assemblée (embeddings e5 + FAISS + Qwen2.5-3B) |
| `06cd_dividende_rag_et_modeles` | 6 | 06c puis 06d : prédire le dividende, 6 modèles comparés, modèle retenu enregistré |
| `07_portefeuille` | 7 | Markowitz, Black-Litterman, LSTM, lecture d'un relevé par PaddleOCR |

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
