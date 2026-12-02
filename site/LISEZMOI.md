# InvestIQ — site web

Interface du projet InvestIQ : rechercher une action de la BVMT, voir son dividende prévu sur 1 à 5 ans
avec une fourchette, lire le signal et ses raisons, construire un portefeuille et interroger l'assistant.

## Lancer

1. Démarrer **Ollama** (pour l'assistant).
2. Depuis le dossier `pi_finance` :

```powershell
python -m uvicorn serveur:app --app-dir site --port 8600
```

3. Ouvrir http://127.0.0.1:8600 (l'assistant est prêt environ 1 minute après le démarrage).

## Les pages

| Page | Adresse | Contenu | État |
|---|---|---|---|
| Accueil | `/` | le constat (chiffres de la phase d'investigation), les 9 modules, les prévisions en direct, le chemin en 4 gestes, la méthode | — |
| Dividendes | `/dividendes` | recherche, fiche action (prévision 1 à 5 ans, fourchette, scénario, sources), suggestions, opportunités | module 6 en ligne |
| Portefeuille | `/portefeuille` | ① décrire (LLM) ② calculer (Black-Litterman) ③ comprendre (explication vérifiée, veille des risques) ④ décider (retirer des actions, recalculer, investir ou non) | module 7 + 07b en ligne |
| Marché | `/marche` | TUNINDEX et chaque action en bougies (TradingView Lightweight Charts), jour ou semaine, MM 20 / MM 50, volumes, plus haut / plus bas sur 1 an, volatilité, liquidité, dividende prévu. Données : `python telecharger_trading.py` les copie dans `data/trading/` | en ligne |
| Assistant | `/assistant` | RAG sur 33 637 extraits du CMF + Qwen local, sources à côté | module 9, français |
| Modules | `/module/1` à `/module/9` | objectif, modèles prévus, avancement, liens entre modules (aperçu de liquidité pour le 2, méthode charia pour le 8) | 1–5 et 8 en développement |

La sélection d'actions (« Ajouter au portefeuille ») est gardée dans le navigateur et suit l'utilisateur d'une page à
l'autre. « J'investis » télécharge un ordre d'achat en CSV : InvestIQ ne passe aucun ordre.

Fichiers : une page HTML par écran, et dans `static/` le design commun (`iq.css`), le code commun (`commun.js` :
en-tête, recherche, sélection, animations GSAP) et un script par page. Les animations respectent
`prefers-reduced-motion`.

## Prévision sur plusieurs années

Le modèle prévoit l'année suivante. Pour 2 à 5 ans, la prévision est enchaînée : le dividende prévu devient le
« dividende précédent » de l'année d'après. La fourchette (8 cas sur 10) vient de 400 trajectoires simulées :
chaque année, la tendance est tirée selon les probabilités du modèle, puis l'ampleur selon les variations réellement
observées pour cette tendance entre 2016 et 2025 (5 % extrêmes écartés). Les comptes futurs sont supposés
« comme le dernier exercice » ; le curseur « croissance du bénéfice » permet de tester un autre scénario.
