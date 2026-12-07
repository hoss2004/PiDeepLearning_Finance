<div align="center">
  <img src="docs/assets/investiq-logo.svg" alt="Logo InvestIQ : trois barres montantes, violet, lavande et blanc" width="88" height="88" />
  <h1>InvestIQ · Bourse de Tunis</h1>
  <p><strong>Comprendre une action avant d'investir.</strong></p>
  <p>Dividendes, marché, liquidité, actionnariat, risque et économie de la BVMT<br/>réunis dans une seule application, avec un assistant qui cite ses sources.</p>
</div>

<div align="center">

![Python](https://img.shields.io/badge/Python-3.11-3b5b7a?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-site%20local-2f6f62?logo=fastapi&logoColor=white)
![LLM](https://img.shields.io/badge/LLM-Gemini%20%C2%B7%20Qwen%20(Ollama)-5b4a8a)
![Langues](https://img.shields.io/badge/Langues-FR%20%C2%B7%20EN%20%C2%B7%20AR%20%C2%B7%20Derja-6b5a3a)

[Explorer](#ce-que-fait-investiq) · [Architecture](#architecture) · [Lancer en local](#lancer-en-local) · [Vérification](#vérification) · [Documentation](#documentation)

</div>

---

InvestIQ répond à trois questions qu'un épargnant se pose sur une action de la Bourse de Tunis : **combien va-t-elle me rapporter ?**, **pourrai-je la revendre ?** et **qu'est-ce qui pourrait la faire chuter ?**

Les chiffres viennent de calculs réels : modèle de dividende entraîné sur les bulletins du CMF (2016–2025), optimisation Black-Litterman, simulation de liquidité sur les volumes BVMT, graphe d'actionnariat daté et sourcé, modèle de risque à 20 séances, lecture de PDF par LayoutLMv3. Les LLM (Gemini, ou Qwen en local via Ollama) **rédigent** les explications à partir de ces chiffres ; ils ne les inventent pas, et plusieurs modules vérifient que chaque nombre du texte figure dans les données.

**InvestIQ informe, il ne conseille pas : il ne passe aucun ordre.** Le bouton « J'investis » télécharge un ordre d'achat en CSV, rien de plus.

## Ce que fait InvestIQ

| Page | Adresse | Ce que vous pouvez faire |
| :--- | :--- | :--- |
| **Accueil** | `/` | Chercher une action, voir les dividendes prévus en direct, parcourir la plateforme. |
| **Marché** | `/marche` | TUNINDEX et chaque action en bougies (jour / semaine), MM 20 / MM 50, volumes, plus haut / plus bas sur un an. |
| **Fiche 360°** | `/action/<isin>` | Tous les modules sur une action : dividende, liquidité, risque, actionnariat, contagion, chocs, avec une synthèse. |
| **Dividendes** | `/dividendes` | Dividende prévu de 1 à 5 ans avec une fourchette, la phrase du bulletin qui prouve chaque dividende passé, un scénario de croissance. |
| **Portefeuille** | `/portefeuille` | Décrire son objectif avec ses mots, calculer la répartition (Black-Litterman), comprendre, retirer des actions, décider. |
| **Risque IA** | `/risk` | Risque à 20 séances, figures de chandeliers vérifiées et contexte des opérations sur titres, pour 15 actions liquides. |
| **Rapports** | `/documents` | Déposer le PDF d'indicateurs trimestriels d'une société : chiffres clés vérifiés, explication simple, tableau CSV, page annotée. |
| **Actionnariat** | `/actionnariat` | Qui détient qui (13 567 entités, 53 073 liens datés et sourcés), chemins entre deux sociétés, prévision de contagion, chocs de cours et leur cause. |
| **Économie** | `/macro` | Questions sur l'économie tunisienne, vérifiées dans le Rapport Annuel 2025 de la BCT, et synthèse PDF. |
| **Liquidité** | `/module/2` | Délai et chances de revendre une position sous 1, 5 et 10 séances (71 actions). |
| **Assistant** | panneau sur toutes les pages | Une question en français, anglais, arabe ou derja : il choisit le bon module, affiche ses chiffres et cite ses sources. |
| **Plateforme** | `/#plateforme`, `/module/<n>` | Les 9 outils, leur méthode et leur état (7 disponibles, 2 à venir : sentiment des médias, filtre charia et ESG). |

Toutes les pages partagent le même en-tête : langue **FR · EN · ع** (l'arabe passe la mise en page de droite à gauche), **thème clair ou sombre** mémorisé, et le bouton de l'assistant. La sélection d'actions (« Ajouter au portefeuille ») suit l'utilisateur d'une page à l'autre.

### Un parcours en quatre gestes

1. **Chercher** — tapez « SFBT » dans l'accueil : la fiche 360° résume dividende, liquidité, risque et actionnariat.
2. **Comparer** — la page Dividendes classe les actions par rendement prévu, face au taux sans risque (TMM 7,5 %).
3. **Répartir** — écrivez « 10 000 DT, prudent, je veux des dividendes » : le LLM traduit la demande, Black-Litterman calcule les parts.
4. **Décider** — retirez les actions que vous refusez, recalculez, puis investissez ou non.

> **Les preuves d'abord.** Un dividende prévu n'est pas un dividende promis, une probabilité de revente n'est pas une garantie d'exécution, et un risque « faible » n'est pas une absence de risque. Chaque chiffre affiché vient d'un modèle ou d'un document daté ; le texte de l'IA ne fait que l'expliquer.

## Architecture

### L'application et ses services

```mermaid
flowchart TB
  U["Navigateur<br/>pages HTML + static/*.js<br/>FR · EN · AR · clair / sombre"]:::shell
  S["serveur.py<br/>FastAPI · uvicorn · port 8600"]:::shell

  subgraph R["Routeurs"]
    H["hub_router<br/>/api/chat · /api/hub/*<br/>assistant unique"]:::hub
    D["moteur (demo/)<br/>/api/action · /api/portefeuille<br/>dividendes · Black-Litterman"]:::rendement
    T["trading.py<br/>/api/marche/*<br/>cours en bougies"]:::marche
    L["liquidite_router<br/>/api/liquidite/*"]:::marche
    O["ownership_router<br/>/api/actionnariat/*"]:::marche
    K["risk_router<br/>/api/risk/*"]:::marche
    M["macro_router<br/>/api/macro/*"]:::marche
    P["documents_router<br/>/api/documents/*<br/>LayoutLMv3"]:::docs
  end

  subgraph DATA["Données locales · data/"]
    DF[("dividende-final<br/>modèle retenu, prévisions")]:::rendement
    RG[("rag<br/>33 637 extraits CMF, FAISS")]:::rendement
    TR[("trading · clean-data<br/>cours 2010–2026")]:::marche
    OW[("ownership<br/>graphe, chocs, contagion")]:::marche
  end

  G["Gemini API<br/>derja · arabe · rédaction"]:::llm
  Q["Ollama local<br/>Qwen · port 11434"]:::llm

  U -->|"pages + JSON"| S
  S --> H & D & T & L & O & K & M & P
  H -->|"faits des modules"| D & T & L & O & K
  D --> DF & RG
  T --> TR
  L --> TR
  O --> OW
  H -->|"rédige"| G
  H -->|"rédige"| Q
  P -->|"explication vérifiée"| G

  classDef shell fill:#12243a,stroke:#758da8,color:#f1f5f9
  classDef hub fill:#2a1f45,stroke:#b9a6ff,color:#f3efff
  classDef rendement fill:#102f43,stroke:#7fd6ff,color:#e7f6ff
  classDef marche fill:#362a20,stroke:#f2a65a,color:#fff0dd
  classDef docs fill:#303238,stroke:#d8d2c4,color:#f7f4eb
  classDef llm fill:#15362e,stroke:#76cdb0,color:#e9fff6
  style R fill:#0e1726,stroke:#53657a,color:#cad5e2
  style DATA fill:#0e1726,stroke:#53657a,color:#cad5e2
```

Le schéma est **logique** : tout tourne dans un seul processus Python (`site/serveur.py`), qui monte chaque routeur. Les données sont des fichiers locaux sous `data/` ; il n'y a pas de base de données serveur. Gemini est le seul service externe, et il est facultatif.

| Frontière | Responsabilité réelle |
| :--- | :--- |
| **Navigateur** | Affichage, traduction (dictionnaire FR / EN / AR), thème, sélection d'actions. Aucune clé, aucun calcul de modèle. |
| **Routeurs FastAPI** | Tous les calculs : prévisions, optimisation, simulations, graphe, lecture de PDF. |
| **`hub_router`** | Comprend la question, choisit le module, rassemble ses chiffres, demande au LLM de les rédiger. |
| **LLM** | Rédaction et compréhension de la langue. Jamais source d'un chiffre. |

### Une question à l'assistant

```mermaid
sequenceDiagram
  actor V as Visiteur
  participant C as chat.js
  participant H as hub_router (/api/chat)
  participant Mo as Module (dividendes, marché, liquidité…)
  participant LLM as Gemini ou Qwen

  V->>C: « chkoun ymalk Poulina ? »
  C->>H: POST /api/chat
  H->>H: détecter la langue (fr · en · ar · derja)
  H->>Mo: chiffres et sources de la société
  Mo-->>H: faits datés
  H-->>C: événements route · etape · carte · sources
  H->>LLM: faits + consigne dans la langue du visiteur
  loop réponse en flux (NDJSON)
    LLM-->>H: texte
    H-->>C: événement texte
  end
  H-->>C: événement fin (durée)
  Note over H,LLM: Derja et arabe → Gemini si une clé existe, sinon Qwen via Ollama
```

Les cartes de chiffres et les sources arrivent **avant** le texte de l'IA : la réponse reste lisible même si le LLM est indisponible. `INVESTIQ_LLM=gemini` ou `ollama` force un moteur pour toutes les langues.

### Lire un rapport trimestriel

```mermaid
flowchart LR
  subgraph A["1 · Lire et vérifier"]
    F["PDF déposé"] --> LM["LayoutLMv3<br/>lignes, colonnes, chiffres"] --> RC["règles comptables<br/>sommes = totaux"]
  end
  subgraph B["2 · Expliquer"]
    RC --> EX["explication calculée<br/>sans IA"] --> LV["LLM facultatif<br/>chaque nombre vérifié"]
  end
  A --> B
  classDef docs fill:#303238,stroke:#d8d2c4,color:#f7f4eb
  classDef llm fill:#15362e,stroke:#76cdb0,color:#e9fff6
  class F,LM,RC,EX docs
  class LV llm
  style A fill:#0e1726,stroke:#53657a,color:#cad5e2
  style B fill:#0e1726,stroke:#53657a,color:#cad5e2
```

Sans clé LLM, l'explication est entièrement calculée. Avec une clé, le texte rédigé est rejeté s'il contient un nombre absent du rapport. Détails : [module1_disclosure/README.md](module1_disclosure/README.md).

## Lancer en local

**Prérequis** : Python **3.11** (testé avec 3.11.0), Git LFS. Facultatif : [Ollama](https://ollama.com) pour l'assistant hors ligne, une clé Gemini pour la derja et l'arabe.

Depuis la racine du dépôt :

```powershell
python -m uvicorn serveur:app --app-dir site --port 8600
```

Puis ouvrir **[http://127.0.0.1:8600](http://127.0.0.1:8600)**. Le serveur charge les modèles au démarrage ; le RAG des bulletins est prêt environ une minute plus tard. Il ne télécharge rien et n'appelle aucun service tant qu'on ne pose pas de question à l'assistant.

<details>
<summary><strong>Première installation</strong></summary>

```powershell
git clone https://github.com/hoss2004/PiDeepLearning_Finance.git
cd PiDeepLearning_Finance
git lfs install
git lfs pull
python -m pip install -r requirements.txt
```

`requirements.txt` couvre aussi les notebooks (torch, PaddleOCR…). Pour le site et la démo seuls, `demo/requirements-demo.txt` suffit, avec `rapidfuzz`, `pymupdf`, `transformers`, `httpx` et `google-genai` en plus.

Modèles locaux, une seule fois :

```powershell
python telecharger_disclosure.py
ollama pull qwen2.5:3b
ollama pull bge-m3
```

`telecharger_disclosure.py` copie le modèle LayoutLMv3 de la page Rapports (environ 480 Mo, Hugging Face). Les données de `data/` sont déjà dans le dépôt ; `telecharger_donnees.py` (Kaggle) et `telecharger_actionnariat.py` ne servent qu'à les régénérer.

</details>

<details>
<summary><strong>Lancement manuel en plusieurs terminaux</strong></summary>

**Terminal 1** — Ollama (si l'application de bureau ne tourne pas déjà) :

```powershell
ollama serve
```

**Terminal 2** — le site :

```powershell
python -m uvicorn serveur:app --app-dir site --port 8600
```

Sous macOS ou Linux, les mêmes commandes fonctionnent dans un terminal bash.

</details>

### Ports

| Service | Port local | Route de santé ou d'entrée |
| :--- | :---: | :--- |
| Site InvestIQ (FastAPI) | `8600` | `/`, `/api/assistant/etat` |
| Page Rapports | `8600` | `/api/documents/etat` |
| Économie (BCT) | `8600` | `/api/macro/etat` |
| Actionnariat | `8600` | `/api/actionnariat/etat` |
| Ollama | `11434` | `/api/tags` |

## Configuration

Le serveur lit `site/.env`, puis `.env` à la racine. Une variable déjà définie dans l'environnement est prioritaire.

```text
variable d'environnement  >  site/.env  >  .env (racine)  >  valeur par défaut du code
```

| Variable | Rôle |
| :--- | :--- |
| `GEMINI_API_KEY` ou `GOOGLE_API_KEY` | Active Gemini pour la derja, l'arabe, l'analyse IA de la liquidité et la rédaction des rapports. |
| `GEMINI_MODEL` | Modèle Gemini essayé en premier ; les suivants servent de repli s'il est saturé. |
| `INVESTIQ_LLM` | `gemini` ou `ollama` : force le moteur de l'assistant pour toutes les langues. |
| `OLLAMA_MODEL` | Modèle Ollama de l'analyse IA de la liquidité (défaut `gemma3:4b`). |
| `ASK_MODEL` · `OWNERSHIP_ASSISTANT_PROFILE` | Assistant Actionnariat : modèle Ollama (défaut `qwen3.5:4b`) et profil `gpu`, `cloud` ou `none`. |
| `GROQ_API_KEY` | Profil `cloud` de l'assistant Actionnariat. |
| `LLM_API_KEY` · `LLM_BASE_URL` · `LLM_MODEL` | Page Rapports : autre LLM au format OpenAI. Sans eux, la clé Gemini du site est utilisée. |
| `DISCLOSURE_MODELE` · `OWNERSHIP_DATA_DIR` · `BGE_M3_PATH` | Autres emplacements pour le modèle LayoutLMv3, les données d'actionnariat et le modèle bge-m3. |

Les clés restent côté serveur : le navigateur ne les voit jamais. `.env` est exclu du dépôt par `.gitignore`.

> **Coût.** Chaque question en derja ou en arabe, chaque analyse IA de liquidité et chaque rapport rédigé appellent l'API Gemini, soumise aux quotas de votre clé. Sans clé, tout fonctionne avec Ollama ou en mode calculé.

## Données et fichiers locaux

| Emplacement | Ce qu'il contient |
| :--- | :--- |
| `data/dividende-final/` | Dividendes votés, modèle retenu (gradient boosting), prévisions, réponses du LLM (13 Mo). |
| `data/rag/` | 33 637 extraits des bulletins du CMF, index FAISS et vecteurs (110 Mo). |
| `data/trading/` · `data/clean-data/` | Cours et volumes 2010–2026, panel de marché nettoyé. |
| `data/ownership/` | Graphe d'actionnariat, cours, chocs et contagion (79 Mo). L'index plein texte `ask/docs.sqlite` (135 Mo) passe par Git LFS. |
| `data/ownership_conversations/` | Conversations enregistrées de l'assistant Actionnariat. |
| `site/liquidite_data/` | Modèle de liquidité du 27 octobre 2026 (71 actions). |
| Navigateur | Langue, thème, sélection d'actions (`localStorage`) et historique du chat (`sessionStorage`). |

**Jamais dans le dépôt** : `.env`, `kaggle.json`, jetons d'accès, le modèle LayoutLMv3 (`module1_disclosure/modele_disclosure_reader/`) et les modèles Ollama.

## Vérification

**Base enregistrée le 7 décembre 2026 : 5 tests unitaires passent** (module Liquidité). Ce n'est ni une mesure de couverture ni une certification.

| Vérification | Résultat enregistré | Commande |
| :--- | :--- | :--- |
| Tests unitaires du site | **5 / 5 OK** (7 déc. 2026) | `python -m unittest discover -s site -p "test_*.py"` |
| Parcours des routes de l'API | **38 / 38 en 200** (7 déc. 2026, script local hors dépôt) | — |
| Page Rapports sur un vrai PDF | **13 indicateurs lus**, fiabilité élevée (SFBT, T3 2026) | `POST /api/documents/analyser` |

```powershell
python -m unittest discover -s site -p "test_*.py"
python -m uvicorn serveur:app --app-dir site --port 8600
```

Le dépôt n'a **pas d'intégration continue** : ces résultats viennent de lancements locaux.

## Limites

- **Dividendes** — le modèle prévoit l'exercice suivant ; de 2 à 5 ans, la prévision est enchaînée et la fourchette s'élargit. Les comptes futurs sont supposés « comme le dernier exercice ».
- **Liquidité** — estimations à partir des volumes passés, avec au plus 15 % des échanges du jour ; pas une garantie d'exécution.
- **Risque IA** — 15 actions liquides seulement ; une probabilité de baisse, pas une prévision de cours.
- **Rapports** — conçu pour les indicateurs trimestriels ; les rapports scannés et les états financiers complets ne sont pas encore lus.
- **Assistant** — la qualité en derja dépend de Gemini ; sans clé, Qwen local répond moins bien en dialecte.
- **À venir** — sentiment des médias et filtre charia / ESG sont décrits sur la plateforme mais pas encore calculés.
- **Dans tout le projet** — aucun conseil d'investissement, aucun ordre passé, aucun lien avec la BVMT, le CMF ou la BCT, et pas d'authentification : le site est prévu pour un usage local.

## Plan du dépôt

```text
site/                  application web : serveur FastAPI, routeurs, pages HTML, static/ (CSS, JS, traductions)
demo/                  moteur des dividendes et du portefeuille, démo Streamlit d'origine
module1_disclosure/    lecture des rapports trimestriels (LayoutLMv3), données d'entraînement
module2_liquidity/     construction du modèle de liquidité
src/                   pipeline Risque IA (YOLO, ResNet, fusion GMU, rapports PDF)
app/                   application Streamlit d'origine de l'assistant macro BCT
notebooks/             notebooks Kaggle : extraction, nettoyage, dividendes, portefeuille, OCR, LLM
data/                  données prêtes pour le site (voir « Données et fichiers locaux »)
models/ artifacts/     modèles du pipeline Risque IA
reports/ results/      rapports PDF et graphiques générés
docs/                  documentation complémentaire et logo
telecharger_*.py       scripts de (re)téléchargement des données et du modèle LayoutLMv3
```

## Documentation

| À lire ensuite | Ce qu'il explique |
| :--- | :--- |
| [site/LISEZMOI.md](site/LISEZMOI.md) | Pages, routes et fonctionnement détaillé du site (liquidité, actionnariat, prévision multi-années). |
| [module1_disclosure/README.md](module1_disclosure/README.md) | Lecture des rapports trimestriels : données, entraînement, vérification. |
| [module2_liquidity/README.md](module2_liquidity/README.md) | Construction du modèle de liquidité. |
| [docs/MACRO_BCT.md](docs/MACRO_BCT.md) | Assistant macro BCT : extraction du rapport, choix du LLM, synthèse PDF. |
| [docs/PRESENTATION_CODE_CHEATSHEET.md](docs/PRESENTATION_CODE_CHEATSHEET.md) | Pipeline Risque IA multimodal. |
| [demo/DEMO.md](demo/DEMO.md) | Démo Streamlit des dividendes et du portefeuille. |

Ce README et `site/LISEZMOI.md` décrivent l'application actuelle. `docs/MACRO_BCT.md` et `demo/DEMO.md` décrivent les versions d'origine des modules, avant leur intégration dans le site.
