<div align="center">
  <img src="docs/assets/investiq-logo.svg" alt="InvestIQ logo: three rising bars in violet, lavender and white" width="88" height="88" />
  <h1>InvestIQ · Tunis Stock Exchange</h1>
  <p><strong>Understand a stock before you invest.</strong></p>
  <p>Dividends, market, liquidity, ownership, risk and the economy of the BVMT<br/>in a single application, with an assistant that cites its sources.</p>
</div>

<div align="center">

![Python](https://img.shields.io/badge/Python-3.11-3b5b7a?logo=python&logoColor=white)
![Django](https://img.shields.io/badge/Django-5.2-0c4b33?logo=django&logoColor=white)
![LLM](https://img.shields.io/badge/LLM-Gemini%20%C2%B7%20Qwen%20(Ollama)-5b4a8a)
![Languages](https://img.shields.io/badge/Languages-FR%20%C2%B7%20EN%20%C2%B7%20AR%20%C2%B7%20Derja-6b5a3a)

[Explore](#what-investiq-does) · [Architecture](#architecture) · [Run locally](#run-locally) · [Verification](#verification) · [Documentation](#documentation)

</div>

---

InvestIQ answers three questions a saver asks about a stock listed on the Tunis Stock Exchange: **how much will it pay me?**, **will I be able to sell it?** and **what could make it fall?**

The numbers come from real computations: a dividend model trained on CMF bulletins (2016–2025), Black-Litterman optimisation, a liquidity simulation on BVMT volumes, a dated and sourced ownership graph, a 20-session risk model, and PDF reading with LayoutLMv3. The LLMs (Gemini, or Qwen locally through Ollama) **write** the explanations from those numbers; they do not invent them, and several modules check that every number in the text appears in the data.

**InvestIQ informs, it does not advise, and it places no orders.** The "J'investis" (I invest) button downloads a buy order as a CSV file, nothing more.

## What InvestIQ does

| Page | Address | What you can do |
| :--- | :--- | :--- |
| **Home** | `/` | Search for a stock, see forecast dividends live, browse the platform. |
| **Market** | `/marche` | TUNINDEX and every stock as candlesticks (daily / weekly), 20 and 50 moving averages, volumes, one-year high / low. |
| **360° sheet** | `/action/<isin>` | Every module for one stock: dividend, liquidity, risk, ownership, contagion, shocks, with a summary. |
| **Dividends** | `/dividendes` | Forecast dividend from 1 to 5 years with a range, the bulletin sentence that proves each past dividend, a growth scenario. |
| **Portfolio** | `/portefeuille` | Describe your goal in your own words, compute the allocation (Black-Litterman), understand it, remove stocks, decide. |
| **AI Risk** | `/risk` | 20-session risk, verified candlestick patterns and corporate-action context, for 15 liquid stocks. |
| **Reports** | `/documents` | Upload a company's quarterly indicators PDF: verified key figures, plain explanation, CSV table, annotated page. |
| **Ownership** | `/actionnariat` | Who owns whom (13,567 entities, 53,073 dated and sourced links), paths between two companies, contagion forecast, price shocks and their cause. |
| **Economy** | `/macro` | Questions about the Tunisian economy, checked against the 2025 BCT Annual Report, with a PDF summary. |
| **Liquidity** | `/module/2` | Time and chances of selling a position within 1, 5 and 10 sessions (71 stocks). |
| **Assistant** | panel on every page | A question in French, English, Arabic or Derja: it picks the right module, shows its numbers and cites its sources. |
| **Platform** | `/#plateforme`, `/module/<n>` | The 9 tools, their method and status (7 available, 2 coming: media sentiment, Sharia and ESG screening). |

Every page shares the same header: language **FR · EN · ع** (Arabic switches the layout to right-to-left), a remembered **light or dark theme**, and the assistant button. The stock selection ("Add to portfolio") follows the user from page to page.

The site's interface is in French by default; English and Arabic are one click away.

### A walkthrough in four steps

1. **Search** — type "SFBT" on the home page: the 360° sheet summarises dividend, liquidity, risk and ownership.
2. **Compare** — the Dividends page ranks stocks by forecast yield, against the risk-free rate (TMM 7.5 %).
3. **Allocate** — write "10,000 TND, cautious, I want dividends": the LLM translates the request, Black-Litterman computes the weights.
4. **Decide** — remove the stocks you reject, recompute, then invest or not.

> **Evidence first.** A forecast dividend is not a promised dividend, a probability of selling is not a guarantee of execution, and a "low" risk is not an absence of risk. Every number on screen comes from a model or a dated document; the AI's text only explains it.

## Architecture

### The application and its services

```mermaid
flowchart TB
  U["Browser<br/>HTML pages + static/*.js<br/>FR · EN · AR · light / dark"]:::shell
  S["Django · manage.py runserver<br/>investiq/urls.py · port 8600"]:::shell

  subgraph R["Routers"]
    H["hub_router<br/>/api/chat · /api/hub/*<br/>single assistant"]:::hub
    D["engine (demo/)<br/>/api/action · /api/portefeuille<br/>dividends · Black-Litterman"]:::rendement
    T["trading.py<br/>/api/marche/*<br/>candlestick prices"]:::marche
    L["liquidite_router<br/>/api/liquidite/*"]:::marche
    O["ownership_router<br/>/api/actionnariat/*"]:::marche
    K["risk_router<br/>/api/risk/*"]:::marche
    M["macro_router<br/>/api/macro/*"]:::marche
    P["documents_router<br/>/api/documents/*<br/>LayoutLMv3"]:::docs
  end

  subgraph DATA["Local data · data/"]
    DF[("dividende-final<br/>selected model, forecasts")]:::rendement
    RG[("rag<br/>33,637 CMF extracts, FAISS")]:::rendement
    TR[("trading · clean-data<br/>prices 2010–2026")]:::marche
    OW[("ownership<br/>graph, shocks, contagion")]:::marche
  end

  G["Gemini API<br/>Derja · Arabic · writing"]:::llm
  Q["Local Ollama<br/>Qwen · port 11434"]:::llm

  U -->|"pages + JSON"| S
  S --> H & D & T & L & O & K & M & P
  H -->|"module facts"| D & T & L & O & K
  D --> DF & RG
  T --> TR
  L --> TR
  O --> OW
  H -->|"writes"| G
  H -->|"writes"| Q
  P -->|"verified explanation"| G

  classDef shell fill:#12243a,stroke:#758da8,color:#f1f5f9
  classDef hub fill:#2a1f45,stroke:#b9a6ff,color:#f3efff
  classDef rendement fill:#102f43,stroke:#7fd6ff,color:#e7f6ff
  classDef marche fill:#362a20,stroke:#f2a65a,color:#fff0dd
  classDef docs fill:#303238,stroke:#d8d2c4,color:#f7f4eb
  classDef llm fill:#15362e,stroke:#76cdb0,color:#e9fff6
  style R fill:#0e1726,stroke:#53657a,color:#cad5e2
  style DATA fill:#0e1726,stroke:#53657a,color:#cad5e2
```

The diagram is **logical**: everything runs in a single Django process started by `site/manage.py`. The data are local files under `data/`; there is **no database** (`DATABASES = {}`) and no user account. Gemini is the only external service, and it is optional.

| Boundary | Actual responsibility |
| :--- | :--- |
| **Browser** | Display, translation (FR / EN / AR dictionary), theme, stock selection. No keys, no model computation. |
| **Django project** | URLs, parameter checks, JSON and streamed responses, static files, HTML pages, model preloading at startup. |
| **Routers (Django views)** | All computation: forecasts, optimisation, simulations, graph, PDF reading. |
| **`hub_router`** | Understands the question, picks the module, gathers its numbers, asks the LLM to write them up. |
| **LLM** | Writing and language understanding. Never the source of a number. |

### How Django serves a request

```mermaid
flowchart LR
  subgraph A["1 · Route"]
    RQ["HTTP request"] --> PU["investiq_site/urls.py"] --> IU["investiq/urls.py<br/>API · static/ · pages"]
  end
  subgraph B["2 · Bind and check"]
    IU --> HT["investiq/http.py<br/>Routeur → Django view"] --> PA["path · query · JSON · multipart<br/>typed, bounded → 422"]
  end
  subgraph C["3 · Compute and answer"]
    PA --> FN["module function<br/>serveur.py · *_router.py"]
    FN --> JR["JsonResponse<br/>errors as {detail}"]
    FN --> SR["StreamingHttpResponse<br/>NDJSON chat"]
    FN --> FR["FileResponse<br/>PDF · PNG"]
  end
  A --> B --> C
  classDef shell fill:#12243a,stroke:#758da8,color:#f1f5f9
  classDef hub fill:#2a1f45,stroke:#b9a6ff,color:#f3efff
  classDef docs fill:#303238,stroke:#d8d2c4,color:#f7f4eb
  class RQ,PU,IU shell
  class HT,PA hub
  class FN,JR,SR,FR docs
  style A fill:#0e1726,stroke:#53657a,color:#cad5e2
  style B fill:#0e1726,stroke:#53657a,color:#cad5e2
  style C fill:#0e1726,stroke:#53657a,color:#cad5e2
```

Each module declares its routes with `@router.get("/api/…")` or `@router.post(...)`. The function stays a plain Python function (the hub and the tests call it directly); `investiq/http.py` turns it into a Django view, reads its parameters from the URL, the query string, the JSON body or the uploaded form, converts them to the annotated type and enforces the declared bounds. A wrong or missing parameter returns **422** with a sentence in French; `HTTPException(404, "…")` returns `{"detail": "…"}` with that status.

| Django file | Role |
| :--- | :--- |
| `site/manage.py` | Entry point: `runserver`, `check`. Adds `site/` to the Python path. |
| `site/investiq_site/settings.py` | One app (`investiq`), the `*.html` pages of `site/` as templates, no database, no session or CSRF middleware, 25 MB upload limit. |
| `site/investiq_site/urls.py` · `wsgi.py` · `asgi.py` | Root URLs and WSGI / ASGI entry points. |
| `site/investiq/apps.py` | `ready()` preloads the dividend model, market, liquidity, bulletin RAG and Qwen, once, in the serving process. |
| `site/investiq/urls.py` | All URLs in order: risk, macro, liquidity, ownership, reports, hub, dividend / portfolio / market API, `static/`, pages. |
| `site/investiq/http.py` | `Routeur`, parameter binding and validation, JSON serialisation (NaN → `null`, numpy and pandas types), errors. |

### A question to the assistant

```mermaid
sequenceDiagram
  actor V as Visitor
  participant C as chat.js
  participant H as hub_router (/api/chat)
  participant Mo as Module (dividends, market, liquidity…)
  participant LLM as Gemini or Qwen

  V->>C: "chkoun ymalk Poulina?"
  C->>H: POST /api/chat
  H->>H: detect the language (fr · en · ar · derja)
  H->>Mo: the company's numbers and sources
  Mo-->>H: dated facts
  H-->>C: events route · etape · carte · sources
  H->>LLM: facts + instruction in the visitor's language
  loop streamed answer (NDJSON)
    LLM-->>H: text
    H-->>C: texte event
  end
  H-->>C: fin event (duration)
  Note over H,LLM: Derja and Arabic → Gemini if a key exists, otherwise Qwen through Ollama
```

The number cards and the sources arrive **before** the AI's text: the answer stays readable even when the LLM is unavailable. `INVESTIQ_LLM=gemini` or `ollama` forces one engine for every language.

| Engine | Policy |
| :--- | :--- |
| **Gemini** (Derja, Arabic) | Fast models first (`gemini-3.1-flash-lite`, then `gemini-2.5-flash`), then the last model that answered; **12 s** without news from a model moves to the next, with no automatic retry; **at most 2 models**, then Qwen. A model that just failed is tried last for 10 minutes. The answer is received in full before it is shown, so a broken stream never leaves a half sentence. |
| **Qwen through Ollama** (French, English, fallback) | Streamed token by token from the local server. |

### Reading a quarterly report

```mermaid
flowchart LR
  subgraph A["1 · Read and check"]
    F["Uploaded PDF"] --> LM["LayoutLMv3<br/>rows, columns, numbers"] --> RC["accounting rules<br/>sums = totals"]
  end
  subgraph B["2 · Explain"]
    RC --> EX["computed explanation<br/>no AI"] --> LV["optional LLM<br/>every number checked"]
  end
  A --> B
  classDef docs fill:#303238,stroke:#d8d2c4,color:#f7f4eb
  classDef llm fill:#15362e,stroke:#76cdb0,color:#e9fff6
  class F,LM,RC,EX docs
  class LV llm
  style A fill:#0e1726,stroke:#53657a,color:#cad5e2
  style B fill:#0e1726,stroke:#53657a,color:#cad5e2
```

Without an LLM key, the explanation is fully computed. With a key, the written text is rejected if it contains a number that is not in the report. Details: [module1_disclosure/README.md](module1_disclosure/README.md).

## Run locally

**Requirements**: Python **3.11** (tested with 3.11.0), **Django 5.2** (tested with 5.2.19), Git LFS. Optional: [Ollama](https://ollama.com) for the offline assistant, a Gemini key for Derja and Arabic.

From the repository root:

```powershell
python site/manage.py runserver 8600 --noreload
```

Then open **[http://127.0.0.1:8600](http://127.0.0.1:8600)**. The server preloads the models in the background; the bulletin RAG is ready about a minute later. It downloads nothing and calls no service until someone asks the assistant a question.

`--noreload` keeps the models in memory while you work. Without it, Django restarts the site, and reloads every model, each time a `.py` file changes. `python site/manage.py check` should answer **"System check identified no issues"**.

The data the site needs (`data/dividende-final`, `data/rag`, `data/trading`, `data/clean-data`, `data/ownership`, `site/liquidite_data`, the AI Risk models) **are in the repository**: after a clone and the install below, every page works. Only the LayoutLMv3 model of the Reports page and the Ollama models are downloaded separately.

<details>
<summary><strong>First install</strong></summary>

```powershell
git clone https://github.com/hoss2004/PiDeepLearning_Finance.git
cd PiDeepLearning_Finance
git lfs install
git lfs pull
python -m pip install -r requirements.txt
```

`requirements.txt` also covers the notebooks (torch, PaddleOCR…). For the site and the demo alone, `demo/requirements-demo.txt` is enough (it includes Django), plus `rapidfuzz`, `pymupdf`, `transformers`, `httpx` and `google-genai`. On an older install that still had FastAPI, add Django once:

```powershell
python -m pip install "django>=5.2,<6"
```

Local models, once:

```powershell
python telecharger_disclosure.py
ollama pull qwen2.5:3b
ollama pull bge-m3
```

`telecharger_disclosure.py` fetches the LayoutLMv3 model used by the Reports page (about 480 MB, Hugging Face). The data in `data/` are already in the repository; `telecharger_donnees.py` (Kaggle) and `telecharger_actionnariat.py` are only needed to regenerate them.

</details>

<details>
<summary><strong>Manual start in several terminals</strong></summary>

**Terminal 1** — Ollama (if the desktop app is not already running):

```powershell
ollama serve
```

**Terminal 2** — the site:

```powershell
python site/manage.py runserver 8600 --noreload
```

On macOS or Linux, the same commands work in a bash terminal.

`runserver` is Django's development server, which fits this local project. For another WSGI or ASGI server, the entry points are `site/investiq_site/wsgi.py` and `site/investiq_site/asgi.py`.

</details>

### Ports

| Service | Local port | Health or entry route |
| :--- | :---: | :--- |
| InvestIQ site (Django `runserver`) | `8600` | `/`, `/api/assistant/etat` |
| Reports page | `8600` | `/api/documents/etat` |
| Economy (BCT) | `8600` | `/api/macro/etat` |
| Ownership | `8600` | `/api/actionnariat/etat` |
| Ollama | `11434` | `/api/tags` |

## Configuration

The server reads `site/.env`, then `.env` at the root. A variable already set in the environment wins.

```text
environment variable  >  site/.env  >  .env (root)  >  default in the code
```

| Variable | Role |
| :--- | :--- |
| `GEMINI_API_KEY` or `GOOGLE_API_KEY` | Enables Gemini for Derja, Arabic, the AI liquidity analysis and report writing. |
| `GEMINI_MODEL` | Gemini model tried first by the assistant; the next ones are fallbacks when it is saturated (see the engine policy above). |
| `INVESTIQ_LLM` | `gemini` or `ollama`: forces the assistant's engine for every language. |
| `OLLAMA_MODEL` | Ollama model for the AI liquidity analysis (default `gemma3:4b`). |
| `ASK_MODEL` · `OWNERSHIP_ASSISTANT_PROFILE` | Ownership assistant: Ollama model (default `qwen3.5:4b`) and profile `gpu`, `cloud` or `none`. |
| `GROQ_API_KEY` | `cloud` profile of the Ownership assistant. |
| `LLM_API_KEY` · `LLM_BASE_URL` · `LLM_MODEL` | Reports page: another OpenAI-compatible LLM. Without them, the site's Gemini key is used. |
| `DISCLOSURE_MODELE` · `OWNERSHIP_DATA_DIR` · `BGE_M3_PATH` | Other locations for the LayoutLMv3 model, the ownership data and the bge-m3 model. |
| `DJANGO_SECRET_KEY` | Fixed Django key. Default: a random key per launch, enough because the site has no session or signed cookie. |
| `DJANGO_DEBUG` | `1` shows Django's debug pages. Default `0`. |
| `DJANGO_ALLOWED_HOSTS` | Comma-separated host names. Default `127.0.0.1,localhost,[::1]`. |
| `INVESTIQ_SANS_PRECHARGEMENT` | Any value skips the model preloading at startup (models then load on first use). |

Keys stay on the server: the browser never sees them. `.env` is excluded from the repository by `.gitignore`.

> **Cost.** Every question in Derja or Arabic, every AI liquidity analysis and every written report calls the Gemini API, subject to your key's quotas. Without a key, everything works with Ollama or in computed mode.

## Data and local files

| Location | What it holds |
| :--- | :--- |
| `data/dividende-final/` | Voted dividends, selected model (gradient boosting), forecasts, LLM answers (13 MB). |
| `data/rag/` | 33,637 extracts from CMF bulletins, FAISS index and vectors (110 MB). |
| `data/trading/` · `data/clean-data/` | Prices and volumes 2010–2026, cleaned market panel. |
| `data/ownership/` | Ownership graph, prices, shocks and contagion (79 MB). The full-text index `ask/docs.sqlite` (135 MB) is **not in the repository**: only its Git LFS pointer (`docs.sqlite.lfs-pointer`) is. |
| `data/ownership_conversations/` | Saved conversations of the Ownership assistant. |
| `site/liquidite_data/` | Liquidity model of 27 October 2026 (71 stocks). |
| Browser | Language, theme, stock selection (`localStorage`) and chat history (`sessionStorage`). |

**Never in the repository**: `.env`, `kaggle.json`, access tokens, the LayoutLMv3 model (`module1_disclosure/modele_disclosure_reader/`) and the Ollama models.

## Verification

**Baseline recorded on 8 December 2026, after the move to Django: 5 unit tests pass** (Liquidity module) and Django's system check reports no issue. This is neither a coverage measure nor a certification.

| Check | Recorded result | Command |
| :--- | :--- | :--- |
| Site unit tests | **5 / 5 OK** (8 Dec 2026) | `python -m unittest discover -s site -p "test_*.py"` |
| Django system check | **0 issues** (8 Dec 2026) | `python site/manage.py check` |
| FastAPI → Django comparison | **50 requests** replayed on both servers (pages, `static/`, every API, error cases): **44 byte-identical**; 5 differ only by the validation message (same status code), now a French sentence; `/assistant` redirects with 302 instead of 307 (8 Dec 2026, local script outside the repository) | — |
| Streamed and file routes on Django | Chat in FR / Derja / Arabic, portfolio watch, AI Risk run (BIAT, chart and PDF), PDF upload on the Reports page: **all answered** (8 Dec 2026) | — |
| Assistant in Derja or Arabic | **2 to 10 s**, complete answers, on 5 questions (8 Dec 2026); before the Gemini fix, from 36 s to more than 4 min | `POST /api/chat` |
| Reports page on a real PDF | **13 indicators read**, high reliability (SFBT, Q3 2026) | `POST /api/documents/analyser` |

```powershell
python -m unittest discover -s site -p "test_*.py"
python site/manage.py check
python site/manage.py runserver 8600 --noreload
```

The repository has **no continuous integration**: these results come from local runs.

## Limitations

- **Dividends** — the model forecasts the next fiscal year; from 2 to 5 years the forecast is chained and the range widens. Future accounts are assumed to be "like the last fiscal year".
- **Liquidity** — estimates from past volumes, with at most 15 % of the day's trading; not a guarantee of execution.
- **AI Risk** — 15 liquid stocks only; a probability of decline, not a price forecast.
- **Reports** — built for quarterly indicators; scanned reports and full financial statements are not read yet.
- **Assistant** — Derja quality depends on Gemini; without a key, or when Google is saturated, local Qwen answers less well in dialect.
- **Ownership full-text search** — `/api/actionnariat/documents` answers 503 until `data/ownership/ask/docs.sqlite` is installed; the graph, contagion and shocks work without it.
- **Server** — Django's `runserver` is a development server; the site has no database, no account, and no CSRF protection, because nothing is stored on behalf of a user.
- **Coming** — media sentiment and Sharia / ESG screening are described on the platform but not computed yet.
- **Across the project** — no investment advice, no orders placed, no link with the BVMT, the CMF or the BCT, and no authentication: the site is meant for local use.

## Repository map

```text
site/                  web application (Django)
  manage.py            start and check the site
  investiq_site/       Django settings, root URLs, WSGI / ASGI
  investiq/            Django app: URLs, Routeur → views, model preloading
  serveur.py           dividend, portfolio, market and page views
  *_router.py          views of each module (hub, macro, liquidity, ownership, reports, risk)
  *.html · static/     pages (Django templates), CSS, JS, translations
demo/                  dividend and portfolio engine, original Streamlit demo
module1_disclosure/    quarterly report reading (LayoutLMv3), training data
module2_liquidity/     building the liquidity model
src/                   AI Risk pipeline (YOLO, ResNet, GMU fusion, PDF reports)
app/                   original Streamlit app of the BCT macro assistant
notebooks/             Kaggle notebooks: extraction, cleaning, dividends, portfolio, OCR, LLM
data/                  data ready for the site (see "Data and local files")
models/ artifacts/     AI Risk pipeline models
reports/ results/      generated PDF reports and charts
docs/                  additional documentation and logo
telecharger_*.py       scripts to (re)download the data and the LayoutLMv3 model
```

## Documentation

| Read next | What it explains |
| :--- | :--- |
| [site/LISEZMOI.md](site/LISEZMOI.md) | Pages, routes, Django structure and detailed behaviour of the site (liquidity, ownership, multi-year forecast). In French. |
| [module1_disclosure/README.md](module1_disclosure/README.md) | Reading quarterly reports: data, training, verification. |
| [module2_liquidity/README.md](module2_liquidity/README.md) | Building the liquidity model. |
| [docs/MACRO_BCT.md](docs/MACRO_BCT.md) | BCT macro assistant: report extraction, LLM choice, PDF summary. |
| [docs/PRESENTATION_CODE_CHEATSHEET.md](docs/PRESENTATION_CODE_CHEATSHEET.md) | Multimodal AI Risk pipeline. |
| [demo/DEMO.md](demo/DEMO.md) | Streamlit demo of dividends and portfolio. |

This README and `site/LISEZMOI.md` describe the current application. `docs/MACRO_BCT.md` and `demo/DEMO.md` describe the original versions of the modules, before they were integrated into the site.
