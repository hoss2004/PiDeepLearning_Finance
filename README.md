# PiDeepLearning_Finance â€” InvestIQ (DevQuant)

**AmÃ©liorer la qualitÃ© et la sÃ©curitÃ© des dÃ©cisions des investisseurs particuliers Ã  la Bourse de Tunis (BVMT).**

Branche de **Houssem Chelbi** : chaÃ®ne de donnÃ©es de marchÃ©, prÃ©vision des dividendes (module 6),
diversification du portefeuille (module 7), assistant RAG, et l'interface web InvestIQ qui relie le tout.

## Contenu

| Dossier | Contenu |
|---|---|
| [`notebooks/`](notebooks) | Les notebooks Kaggle du projet, avec leurs sorties |
| [`site/`](site) | **InvestIQ**, le site web : recherche d'une action, prÃ©vision du dividende sur 1 Ã  5 ans, portefeuille, assistant |
| [`demo/`](demo) | DÃ©mo Streamlit en 3 onglets, et `moteur.py`, le moteur partagÃ© avec le site |
| [`api_kaggle/`](api_kaggle) | Petite API (FastAPI) pour consulter les notebooks d'un compte Kaggle |
| `telecharger_donnees.py` | Copie en local les sorties des notebooks (datasets Kaggle), facultatif |

## Les notebooks, dans l'ordre de la chaÃ®ne

| Notebook | Module | RÃ´le |
|---|---|---|
| `01_extraction_volumes_ocr` | 1 | Extraire par OCR les volumes et cours des bulletins de la BVMT |
| `02_nettoyage_panel_marche` | 2 | Nettoyer et construire le panel de marchÃ© 2025 (cours, liquiditÃ©) |
| `02b_risque_liquidite` | 2 | PrÃ©dire un risque de baisse de liquiditÃ© |
| `02c_exploration_cotations` | 2 | Exploration des cotations (premiers essais) |
| `03a_avis_officiels_ocr` | 1 | RepÃ©rer les avis officiels et lire leurs pages par OCR |
| `06a_collecte_documents_cmf` | 6 | Collecter les bulletins officiels du CMF |
| `06b_etats_financiers_tatr` | 6 | Lire les Ã©tats financiers avec Table Transformer (TATR) |
| `06c_dividende_llm_rag` | 6 | Retrouver le dividende votÃ© par chaque assemblÃ©e (embeddings e5 + FAISS + Qwen2.5-3B) |
| `06cd_dividende_rag_et_modeles` | 6 | 06c puis 06d : prÃ©dire le dividende, 6 modÃ¨les comparÃ©s, modÃ¨le retenu enregistrÃ© |
| `07_portefeuille` | 7 | Markowitz, Black-Litterman, LSTM, lecture d'un relevÃ© par PaddleOCR |
| `07b_portefeuille_llm_rag` | 7 + 9 | **LLM + RAG dans le portefeuille** : comprendre la demande, expliquer avec vÃ©rification des chiffres, veille des risques prouvÃ©e par citation â€” avec les traces de test |

### 07b en bref : Â« le LLM extrait, les rÃ¨gles dÃ©cident Â»

Le LLM (Qwen2.5-3B) ne choisit **aucun** poids : Black-Litterman calcule. Le LLM comprend la demande
(Â« 50 000 DT, prudent, pas de banques Â»), explique le portefeuille Ã  partir des vrais chiffres, et repÃ¨re les
Ã©vÃ©nements dans les bulletins du CMF. Des rÃ¨gles ancrent chaque sortie dans le texte :

| Mesure (notebook 07b) | LLM seul | LLM + rÃ¨gles |
|---|---|---|
| Demandes entiÃ¨rement comprises, sur 10 demandes jamais vues | 50 % | 80 % |
| Alertes de veille | niveau choisi par le LLM | niveau dÃ©duit de l'Ã©vÃ©nement, seulement si la phrase citÃ©e existe et le prouve |
| Explications | â€” | chaque nombre comparÃ© aux chiffres du calcul (fidÃ©litÃ© 86 Ã  100 %) |

Limite documentÃ©e : le contrÃ´le vÃ©rifie qu'un nombre existe, pas qu'il est bien employÃ© ; les explications restent
Ã  relire.

Les notebooks sont aussi publics sur Kaggle (compte `houssemchelbi`).

## Lancer le site InvestIQ

```bash
python -m pip install -r demo/requirements-demo.txt
python telecharger_donnees.py          # donnÃ©es produites par les notebooks (compte Kaggle requis)
python -m uvicorn serveur:app --app-dir site --port 8600
```

Puis ouvrir http://127.0.0.1:8600. L'assistant a besoin d'[Ollama](https://ollama.com) avec un modÃ¨le Qwen
(par exemple `ollama pull qwen2.5:3b`). Le reste fonctionne sans lui.

La dÃ©mo Streamlit : `python -m streamlit run demo/app.py`.

## DonnÃ©es

Les donnÃ©es ne sont pas dans ce dÃ©pÃ´t : elles sont **produites par les notebooks** sur Kaggle et enregistrÃ©es
comme datasets (`dividende-final`, `bvmt-06c-dividende-rag`, `clean-data`). Pour faire tourner le site sur un PC,
`telecharger_donnees.py` les copie dans `data/` au lieu de relancer toute la chaÃ®ne (â‰ˆ 1 h 30 de GPU pour l'Ã©tape LLM).

## ModÃ¨les utilisÃ©s par le site

- **PrÃ©vision du dividende** : Gradient boosting (scikit-learn 1.6.1) retenu au 06d, appris sur 246 exemples
  (2016â€“2025). Au-delÃ  d'un an, la prÃ©vision est enchaÃ®nÃ©e annÃ©e aprÃ¨s annÃ©e, et la fourchette vient de
  400 trajectoires simulÃ©es.
- **Portefeuille** : Black-Litterman et optimisation moyenne-variance (07), covariance Ledoit-Wolf.
- **Assistant** : embeddings `intfloat/multilingual-e5-small` sur 33 637 extraits du CMF, rÃ©ponse par Qwen (Ollama).

## RÃ©sultats honnÃªtes (contrÃ´le du 06d)

Chaque annÃ©e, le modÃ¨le apprend uniquement sur les annÃ©es prÃ©cÃ©dentes, puis prÃ©voit l'annÃ©e suivante :
tendance juste dans **51 %** des cas ; erreur moyenne **0,43 DT** sur le dividende, contre **0,39 DT** pour la
rÃ¨gle Â« comme l'an dernier Â». RÃ©duire cet Ã©cart est l'objectif suivant du module 6.

> InvestIQ informe, il ne conseille pas : la dÃ©cision d'investir appartient Ã  l'investisseur.
