# Données du module de liquidité

Ce petit instantané local est utilisé par le module 2 d'InvestIQ. Garder ces fichiers
ensemble lors de la mise à jour des résultats du modèle :

- `panel_exit_2026_fused.json` : prédictions, résidus de calibration et métadonnées des actions.
- `panel_equities.csv` : observations BVMT récentes utilisées pour le contexte des positions.
- `daily_context.csv` : contexte quotidien du marché.
- `master_stocks.csv` : correspondance entre ISIN, mnémo, nom et secteur.

Le modèle chargé est daté du 27 octobre 2026 et contient 71 actions scorées. Les résultats
restent des estimations conditionnelles.
