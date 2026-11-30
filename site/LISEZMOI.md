# InvestIQ — site web

Interface du projet InvestIQ (DevQuant) : rechercher une action de la BVMT, voir son dividende prévu sur 1 à 5 ans
avec une fourchette, lire le signal et ses raisons, construire un portefeuille et interroger l'assistant.

## Lancer

1. Démarrer **Ollama** (pour l'assistant).
2. Depuis le dossier `pi_finance` :

```powershell
python -m uvicorn serveur:app --app-dir site --port 8600
```

3. Ouvrir http://127.0.0.1:8600 (l'assistant est prêt environ 1 minute après le démarrage).

## Comment les sections sont reliées

| Section | Utilise | Mène à |
|---|---|---|
| Recherche (haut de page) | les 75 actions cotées | la fiche de l'action |
| Fiche action | modèle du 06d (prévision 1 à 5 ans + fourchette), dividendes lus par le RAG (06c), liquidité 2025 | « Ajouter au portefeuille », « Demander à l'assistant » |
| Opportunités | les 44 prévisions, classées par rendement prévu vs TMM | la fiche de l'action (clic sur une ligne) |
| Portefeuille | votre sélection (≥ 3 actions) ou les actions liquides, Black-Litterman du 07 | revenus de dividendes prévus par année |
| Portefeuille + LLM (07b) | « Décrivez votre objectif » → paramètres compris par le LLM et vérifiés par des règles ; « Expliquer » → explication sourcée, chiffres vérifiés ; « Veille des risques » → événements des bulletins récents, prouvés par citation | — |
| Assistant | RAG sur 33 637 extraits du CMF + Qwen local | sources affichées à côté |
| Méthode | contrôle honnête du modèle (prédictions faites sans connaître l'année) | — |

## Prévision sur plusieurs années

Le modèle prévoit l'année suivante. Pour 2 à 5 ans, la prévision est enchaînée : le dividende prévu devient le
« dividende précédent » de l'année d'après. La fourchette (8 cas sur 10) vient de 400 trajectoires simulées :
chaque année, la tendance est tirée selon les probabilités du modèle, puis l'ampleur selon les variations réellement
observées pour cette tendance entre 2016 et 2025 (5 % extrêmes écartés). Les comptes futurs sont supposés
« comme le dernier exercice » ; le curseur « croissance du bénéfice » permet de tester un autre scénario.
