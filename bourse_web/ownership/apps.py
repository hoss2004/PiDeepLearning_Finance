from django.apps import AppConfig


class OwnershipConfig(AppConfig):
    name = "ownership"
    verbose_name = "Ownership & contagion"
    default_auto_field = "django.db.models.BigAutoField"

    def ready(self):
        from .engine.ask import provisional
        from .models import DatabaseCache
        provisional.cache = DatabaseCache()          # documents read on the spot: kept in the database
