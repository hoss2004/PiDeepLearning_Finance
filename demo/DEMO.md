# Démo en direct — Dividendes et portefeuille (Bourse de Tunis)

Application web locale qui enchaîne, **en direct**, les modules 6 et 7 des notebooks Kaggle :

| Onglet | Ce qui est calculé en direct | Notebook d'origine |
|---|---|---|
| 🔎 1. Assistant RAG | encodage de la question (e5), recherche parmi 33 637 passages, réponse du LLM Qwen (Ollama, GPU) avec sources | 06c |
| 🎯 2. Prédiction | probabilités hausse / stable / baisse / aucun et dividende prédit par le modèle retenu (`modele.joblib`) ; les comptes sont modifiables (« et si… ? ») | 06d |
| 💼 3. Portefeuille | univers investissable, risque (Ledoit-Wolf), Black-Litterman, 5 portefeuilles, frontière efficiente, ordre d'achat en nombre d'actions | 07 |

Les onglets sont reliés : un dividende recalculé à l'onglet 2 peut être envoyé au portefeuille de l'onglet 3.

## Lancer la démo

1. Vérifier qu'**Ollama** est lancé (icône dans la barre des tâches).
2. Dans le dossier du projet :

```powershell
python -m streamlit run demo/app.py
```

3. Le navigateur s'ouvre sur http://localhost:8501. Le premier chargement prend environ 1 minute
   (modèle d'embeddings + LLM chargé sur le GPU) ; ensuite tout est rapide.

## Scénario conseillé (5 minutes)

1. **Assistant RAG** — société *SFBT*, AG *2025* : « Quel dividende la SFBT a-t-elle distribué au titre de
   l'exercice 2024, et quand a-t-il été mis en paiement ? ». Montrer les extraits retrouvés et la réponse qui les cite.
   Changer de société ou poser une question libre devant le jury.
2. **Prévision du prochain dividende** — le classement montre, pour chaque action, le dividende prévu pour
   l'exercice 2026 (voté au printemps 2027), le rendement prévu au cours actuel et un avis
   (🟢 intéressant si le rendement dépasse le TMM et que le dividende ne baisse pas). Choisir une société,
   modifier une hypothèse de comptes 2026, puis envoyer le scénario au portefeuille. La vue « Contrôle »
   montre honnêtement les erreurs passées du modèle (prédictions faites sans connaître l'année prédite).
   *(Ancien scénario sur le passé :)* MONOPRIX (par défaut) : « hausse » à 95 %, 0,178 DT prédit pour 0,200 DT voté.
   Remplacer la valeur du champ `croissance_benefice` par `-0.8`, Entrée :
   la confiance tombe à 64 % et le dividende prédit à 0,163 DT (bouton « Revenir aux vrais comptes » pour
   annuler). Cliquer sur
   « Utiliser ce dividende dans le portefeuille ».
   (Remarque : le modèle n'utilise presque pas la variable `perte`, trop peu d'exemples en perte.)
3. **Portefeuille** — avec 100 000 DT, Black-Litterman retient 16 actions : rendement attendu 9,4 %,
   risque 7,4 %, environ 7 800 DT de dividendes par an, et le nombre d'actions à acheter pour chacune.
   Passer à 250 000 DT, faire varier le poids maximal et l'aversion au risque : les 5 portefeuilles, la frontière
   efficiente et l'ordre d'achat se recalculent (moins d'une seconde). Exclure une action pour montrer la
   réaction de l'optimiseur.

## Temps de réponse mesurés sur ce PC

| Étape | Durée |
|---|---|
| Démarrage (index RAG + modèle d'embeddings + Qwen sur le GPU) | ~30–60 s (la toute première fois : ~4 min, téléchargement du modèle d'embeddings) |
| Recherche des extraits | ~150 ms |
| Réponse de `qwen3.5:4b` | 4–10 s |
| Prédiction du dividende | instantanée |
| 5 portefeuilles + frontière efficiente | < 1 s |

Conseil : lancez l'application quelques minutes avant la présentation et posez une première question
pour que tout soit chargé.

## Données (téléchargées depuis Kaggle dans `data/`)

- `dividende-final` : dividendes lus (06c), base d'apprentissage, prédictions et modèle retenu (06d)
- `rag` (bvmt-06c-dividende-rag) : passages et vecteurs de l'index RAG
- `clean-data` : cours et liquidité 2025

## Installation sur un autre PC

```powershell
python -m pip install --user --index-url https://download.pytorch.org/whl/cpu torch
python -m pip install --user -r demo/requirements-demo.txt
```

`scikit-learn` doit rester en **1.6.1** (version de Kaggle) pour charger `modele.joblib`.

## Matériel

LLM : le plus gros Qwen installé dans Ollama est choisi par défaut (`qwen3.5:4b`), modifiable dans la barre latérale.
Sur la RTX 3050 (4 Go), la génération va à environ 17 jetons/s.
