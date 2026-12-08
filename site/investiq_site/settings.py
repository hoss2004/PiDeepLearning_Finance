"""
Réglages Django du site InvestIQ.

Le site n'a pas de comptes ni de base de données : les données viennent des fichiers du projet
(data/, results/, modèles). Les clés (GEMINI_API_KEY…) sont lues dans .env par serveur.py.
"""
import os
from pathlib import Path

from django.core.management.utils import get_random_secret_key

SITE_DIR = Path(__file__).resolve().parent.parent          # le dossier site/
BASE_DIR = SITE_DIR.parent                                 # la racine du dépôt

# Pas de session ni de cookie signé : une clé aléatoire par lancement suffit, sauf si on en fixe une.
SECRET_KEY = os.environ.get("DJANGO_SECRET_KEY") or get_random_secret_key()
DEBUG = os.environ.get("DJANGO_DEBUG", "0") == "1"
ALLOWED_HOSTS = [h for h in os.environ.get("DJANGO_ALLOWED_HOSTS", "127.0.0.1,localhost,[::1]").split(",") if h]

INSTALLED_APPS = [
    "investiq",
]

MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]

ROOT_URLCONF = "investiq_site.urls"
WSGI_APPLICATION = "investiq_site.wsgi.application"
ASGI_APPLICATION = "investiq_site.asgi.application"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [SITE_DIR],                                # les pages HTML du site (index.html, marche.html…)
        "APP_DIRS": False,
        "OPTIONS": {"context_processors": []},
    },
]

DATABASES = {}                                             # aucune base : tout est en fichiers

APPEND_SLASH = False                                       # les URL de l'API n'ont pas de « / » final
USE_I18N = False
USE_TZ = True
TIME_ZONE = "Africa/Tunis"
DEFAULT_CHARSET = "utf-8"

STATIC_URL = "/static/"
STATICFILES_DIRS = [SITE_DIR / "static"]

# Rapports PDF envoyés à /api/documents/analyser : 20 Mo au maximum (contrôlé dans documents_router).
DATA_UPLOAD_MAX_MEMORY_SIZE = 25 * 1024 * 1024
FILE_UPLOAD_MAX_MEMORY_SIZE = 25 * 1024 * 1024

LOGGING = {
    "version": 1,
    "disable_existing_loggers": False,
    "handlers": {"console": {"class": "logging.StreamHandler"}},
    "loggers": {"investiq": {"handlers": ["console"], "level": "INFO"}},
}
