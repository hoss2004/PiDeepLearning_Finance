# Module 1 — Disclosure Reader (lire les rapports trimestriels)

**Auteur :** Rakia (branche `Rakia`) · **Page du site :** `/documents`

On dépose le PDF d'indicateurs trimestriels d'une société cotée (publié sur le site du CMF ou de la BVMT).
Un modèle **LayoutLMv3** (image + texte + position des mots) reconnaît chaque élément du tableau
(libellés, chiffres du trimestre, de l'an dernier, cumuls…). On en tire les chiffres clés et une explication
en langage simple. Si un LLM est configuré, il rédige le texte à partir des seuls chiffres lus, et chaque nombre
de son texte est vérifié automatiquement ; sinon les phrases sont calculées sans IA générative.

## Utiliser

```powershell
pip install -r requirements.txt
python telecharger_disclosure.py                                  # le modèle, depuis Hugging Face
python -m uvicorn serveur:app --app-dir site --port 8600          # puis http://127.0.0.1:8600/documents
```

Démo autonome (Gradio), sans le reste du site :

```powershell
python module1_disclosure/src/app.py
```

Explication rédigée par un LLM (facultatif) : variables `LLM_API_KEY`, `LLM_BASE_URL` (par défaut Gemini),
`LLM_MODEL` (par défaut `gemini-2.5-flash`). Toute API au format OpenAI convient (Groq, Ollama…).

## Fichiers

| Fichier | Rôle |
|---|---|
| `src/disclosure_moteur.py` | Le moteur : lecture de la page, prédiction, tableau, chiffres clés, explication |
| `src/redaction.py` | Rédaction par LLM à partir des chiffres vérifiés + contrôle de chaque nombre |
| `src/reconstruire.py` | Règles comptables (colonnes, unités, contrôles somme = total) |
| `src/app.py` | Démo Gradio autonome |
| `src/collecte.py` … `src/entrainer.py` | Pipeline de données et d'entraînement (ci-dessous) |
| `../site/documents_router.py` | Routes FastAPI `/api/documents/etat` et `/api/documents/analyser` |
| `../site/documents.html`, `../site/static/documents.js` | La page `/documents` |

## Pipeline (reproduire le modèle)

| Étape | Script | Résultat |
|---|---|---|
| 1. Collecter | `collecte.py`, `enrichir_sources.py` | 2 009 PDF, 87 sociétés, 2019–2026 |
| 2. Contrôler | `audit.py`, `qualite_texte.py` | PDF lisibles / scannés / en arabe |
| 3. Représenter | `representer.py` | image de chaque page + mots + positions |
| 4. Pré-annoter | `reconstruire.py` | étiquettes par règles + contrôles comptables |
| 5. Découper | `constituer_jeux.py` | train / val / test par société (sociétés du test jamais vues) |
| 6. Corriger | `exporter_label_studio.py` + Label Studio | pages vérifiées à la main |
| 7. Préparer | `preparer_dataset.py` | jeux au format LayoutLMv3 |
| 8. Entraîner | `entrainer.py` (Colab T4) | F1 ≈ 0,83 sur des sociétés jamais vues |

Les données lourdes (PDF, images des pages, modèle) ne sont pas dans Git : les scripts les régénèrent et
le modèle est sur Hugging Face (`RakiaY/disclosure-reader-layoutlmv3`).
