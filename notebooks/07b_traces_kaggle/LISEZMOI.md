# Traces du notebook 07b, exécuté sur Kaggle

Exécution : Kaggle, GPU T4, LLM **Qwen/Qwen2.5-3B-Instruct** (transformers), entrées `clean_data` et `dividende_final`.
Notebook : https://www.kaggle.com/code/houssemchelbi/07b-portefeuille-avec-llm-et-rag (version 2, sorties visibles sur Kaggle).

| Fichier | Contenu |
|---|---|
| `bilan_tests.csv` | Bilan chiffré des tests |
| `test_comprehension.csv` | 30 demandes (20 de conception, 10 de validation) : LLM seul vs LLM + règles, champ par champ |
| `test_explications.json` | 3 explications de portefeuille, fidélité des chiffres, nombres non vérifiés |
| `test_veille.csv` | Veille des risques sur 14 actions : événement, citation, preuve, niveau |
| `secteurs.csv` | Secteur de chaque société cotée |

## Bilan (Kaggle, GPU)

| Mesure | Valeur |
|---|---|
| Demandes comprises, 10 demandes jamais vues — LLM seul | 60 % (6/10) |
| Demandes comprises, 10 demandes jamais vues — LLM + règles | 70 % (7/10) |
| Demandes comprises — conception (a servi à écrire les règles) | 100 % |
| JSON lisible | 100 % |
| Fidélité des chiffres des explications | 100 % |
| Explications citant une source | 0 % |
| Alertes signalées par le LLM / prouvées | 2 sur 14 / 50 % |
| Temps de réponse médian | 4,5 s |

## Erreurs restantes (validation) — pistes d'amélioration

- « prêt à prendre des risques pour gagner plus » : profil dynamique non reconnu par les règles.
- « rien dans l'immobilier ni le transport » : « rien dans » n'est pas compté comme négation → immobilier manqué.
- « croissance à long terme » : horizon mis à 5 ans par le LLM, non justifié par un nombre.

Les règles n'ont volontairement pas été corrigées sur ces exemples, pour que le score de validation reste honnête.
Le Qwen2.5-3B ne recopie pas les références [n] ; dans l'application, le modèle Qwen 3.5 4B les cite.
