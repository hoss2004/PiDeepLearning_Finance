import os
import sys
import threading

from django.apps import AppConfig

# Commandes manage.py qui ne servent pas le site : pas de préchargement des modèles.
_SANS_PRECHARGEMENT = {"check", "test", "makemigrations", "migrate", "shell", "showmigrations", "collectstatic",
                       "help", "version", "diffsettings"}


class InvestIQConfig(AppConfig):
    name = "investiq"
    verbose_name = "InvestIQ"

    def ready(self):
        """Équivalent de l'ancien « startup » : charge les modèles (prévision, marché, liquidité, RAG, Qwen)
        une fois, dans le processus qui sert les pages."""
        commande = sys.argv[1] if len(sys.argv) > 1 else ""
        if commande in _SANS_PRECHARGEMENT or os.environ.get("INVESTIQ_SANS_PRECHARGEMENT"):
            return
        # Avec l'autoreload de runserver, ready() tourne aussi dans le processus surveillant : on l'ignore.
        if commande == "runserver" and "--noreload" not in sys.argv and os.environ.get("RUN_MAIN") != "true":
            return
        import serveur
        threading.Thread(target=serveur._demarrage, name="investiq-demarrage", daemon=True).start()
