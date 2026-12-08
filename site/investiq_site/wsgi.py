"""Point d'entrée WSGI (waitress, gunicorn…)."""
import os
import sys
from pathlib import Path

from django.core.wsgi import get_wsgi_application

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))      # le dossier site/
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "investiq_site.settings")
application = get_wsgi_application()
