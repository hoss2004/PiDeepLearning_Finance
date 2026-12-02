# Project (Django)

The team's web application. Each part is a Django app; add yours next to the existing one.

```
bourse_web/                  the project folder (django-admin startproject bourse_web)
├── manage.py
├── bourse_web/              the project's own package: shared by the whole team
│   ├── settings.py          installed apps, database, login, settings of each app
│   ├── urls.py              one line per app
│   ├── wsgi.py, asgi.py
│   └── templates/           shared layout: base.html (site header), home.html, registration/login.html
└── ownership/               an app (python manage.py startapp ownership): everything of that app
    ├── models.py, views.py, urls.py, admin.py, apps.py, migrations/
    ├── templates/ownership/, static/ownership/, templatetags/
    ├── collector/           the data collector: scrapers of the sources, AI reading of new documents (extract/,
    │                        auto/ = runs on Kaggle), graph building, weekly.py (the weekly update), export.py
    ├── engine/              the analysis the pages use: ask/ (the assistant = RAG: search index, tools, model loop,
    │                        reading a new document on the spot, PDF), contagion/ (forecasts, deep search), guide.py
    └── management/commands/ ownership_data (install / check the data), ownership_update (weekly update)
```

Each member's app lives in its own folder next to `ownership/`; only `bourse_web/` (settings, URLs, shared layout) is
changed together.

| App | What it does | URL |
|---|---|---|
| `ownership` | Tunisian companies and their ties (owners, subsidiaries, boards, loans, business ties, auditors) with their sources, price shocks and their causes, contagion forecasts, an assistant that answers questions in plain language | `/ownership/` |

## Setup

Needs Python 3.12 or newer. To save conversations as PDF, the machine also needs Chrome, Chromium or Edge (Edge
comes with Windows); everything else works without it.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                        # then fill what you need
python manage.py migrate
python manage.py createsuperuser            # every page needs a login
python manage.py ownership_data install ownership_data_<date>.tar.gz    # the ownership app's data (see below)
python manage.py runserver                  # http://127.0.0.1:8000
```

## The ownership app's data

The app reads a data folder (`data/ownership/`, about 220 MB), which is not in the repository. It comes as an archive
`ownership_data_<date>.tar.gz` (about 50 MB) from the app's owner (attached to the repository's latest GitHub Release,
or shared directly). Install a new archive the same way when one is published; a
running server picks it up by itself.

- `python manage.py ownership_data check` shows what is installed.
- Without the data, the app's pages say so and the rest of the site works normally.

## The data collector (the app's owner / the server)

The pages never wait for a source: they read the data folder. The collector keeps it fresh once a week:

```bash
python manage.py ownership_update             # ~1-3 h, mostly polite waiting on the sources' websites
python manage.py ownership_update --status    # last run: steps done / failed (also the "Data updates" page, staff only)
```

1. New exchange bulletins, prices and data files, company filings and their texts, issuer pages (every 4 weeks),
   dividends and meetings, notices, threshold and insider declarations, Official Gazette notices, ilboursa prices and
   headlines, GLEIF parents (monthly).
2. Graph rebuilt (dated links, listed pairs), search index rebuilt, then the data folder replaced in one go (the
   running pages switch to it by themselves).
3. With `KAGGLE_USERNAME` / `KAGGLE_API_TOKEN` in `.env`: the new notices, report pages and price shocks are read by
   the AI model on Kaggle (free GPU; it can wait hours for a machine), checked, added to the graph, and step 2 again.

It works in `OWNERSHIP_COLLECTOR_DIR` (default `data/collector`): a copy of the full collection (~13 GB, from the
app's owner), to which each run only adds what is new. It needs Linux or macOS, the collector packages of
`requirements.txt` and `pdftotext` (`apt install poppler-utils`). On a server, run it every week with a timer, e.g. a
systemd user timer (`OnCalendar=Sat 07:00`, `Persistent=true`) or cron (`0 7 * * 6 cd <project> && .venv/bin/python
manage.py ownership_update`). A step that fails (a source changed its pages) is logged; the other steps still run and
the pages keep the last good data.

Teammates do not need any of this: they install the data archive (above).

## Using the ownership app from your app

- **Links:** `{% url 'ownership:entity' node_id %}` is a company page; `{% url 'ownership:home' %}` is the app's start
  page.
- **JSON API:** `/ownership/api/` lists every endpoint.
  - Companies, people and funds: `entities/?q=`, `entities/<id>/` and `entities/<id>/ties/<section>/`.
  - Market data per company: `prices/`, `shocks/`, `dividends/` and `funds/`.
  - Across companies: `connections/`, `forecast/` and `documents/`.
  - Conversations with the assistant: `conversations/`.
- **Ids:**
  - listed companies: ISIN (e.g. `TN0001100254`);
  - other companies: `RNE:<registry id>` or `ORG:<name>`;
  - investment funds: `FUND:<name>`;
  - people: `PERSON:<name>`.
- **Settings** (all optional, in `.env`):
  - `OWNERSHIP_DATA_DIR`: where the data folder is;
  - `OWNERSHIP_COLLECTOR_DIR`: the collector's working folder (only where the weekly update runs);
  - `OWNERSHIP_BROWSER`: the Chrome / Chromium / Edge program for PDFs, only if it is not found by itself;
  - `OWNERSHIP_ASSISTANT_PROFILE`: `none` (no AI model), `cloud` (free online model, needs `GROQ_API_KEY`) or
    `gpu` (Ollama on the machine). Each member uses their own free key in their own `.env`: a key is personal,
    its free daily limit is shared by everyone using it, and a key pushed to GitHub gets blocked. With `cloud` or `gpu`, the assistant also reads on the spot a document that is
    not in the data yet (its links are shown as provisional and kept in the database, table "Provisional readings"
    in the admin).

## Adding your app

1. `python manage.py startapp <name>`, then add `"<name>"` to `INSTALLED_APPS` in `bourse_web/settings.py`.
2. Add `path("<name>/", include("<name>.urls"))` to `bourse_web/urls.py`, and a link in `bourse_web/templates/base.html` (the site
   header) and `bourse_web/templates/home.html`.
3. Your templates can `{% extends "base.html" %}` and fill `{% block content %}` (and `head`, `scripts`, `title`).
   `bourse_web/templates/base.html` is the shared layout; change it as a team.

## Production

- In `.env`:
  - `DJANGO_DEBUG=0`
  - `DJANGO_SECRET_KEY=<long random text>`
  - `DJANGO_ALLOWED_HOSTS=<domain>`
  - `DJANGO_CSRF_TRUSTED_ORIGINS=https://<domain>`
- Then run `python manage.py collectstatic` and serve with `gunicorn bourse_web.wsgi -w 2 --timeout 180`. The assistant's
  answers can take up to a minute.
- The weekly update: see "The data collector" above. A server ready for both (site as a service, weekly timer, data copy): `deploy/README.md`.
- Several users: switch to PostgreSQL with the `POSTGRES_*` variables in `.env`; SQLite is fine for a few.
