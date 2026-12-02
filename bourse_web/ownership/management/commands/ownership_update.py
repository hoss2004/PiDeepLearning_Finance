"""The weekly update (ownership.collector.weekly), with the folders from the settings.

    python manage.py ownership_update                    every step: new documents and prices, graph, search index,
                                                         data folder, then the AI reading on Kaggle (KAGGLE_API_TOKEN)
    python manage.py ownership_update --no-ai            without the AI reading
    python manage.py ownership_update --only graph,"data folder"   some steps only (names as in the log / status page)
    python manage.py ownership_update --status           the last run's summary

OWNERSHIP_COLLECTOR_DIR = the collector's working folder (downloads, tables, AI answers, graph: ~13 GB, a copy of the
full collection); the pages keep reading OWNERSHIP_DATA_DIR, which the update replaces at once at the end. Schedule it
weekly on the server (systemd timer or cron, README); one run at a time.
"""
import json

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from ownership import data


class Command(BaseCommand):
    help = "Weekly update: collect what is new, rebuild the graph, the search index and the data folder."

    def add_arguments(self, p):
        p.add_argument("--only", default="", help="comma-separated step names")
        p.add_argument("--no-ai", action="store_true", help="skip the AI reading on Kaggle")
        p.add_argument("--status", action="store_true", help="show the last run's summary and stop")

    def handle(self, *a, **o):
        out = data.collector_dir()
        if o["status"]:
            st = data.last_update()
            if not st:
                raise CommandError(f"no update has run yet in {out}")
            self.stdout.write(json.dumps(st, indent=1, ensure_ascii=False))
            return
        if not (out / "graph").exists():
            raise CommandError(f"{out} is not a collector working folder (no graph/): copy the full collection there "
                               "first and set OWNERSHIP_COLLECTOR_DIR (README, 'The data collector')")
        from ownership.collector.weekly import run
        only = {x.strip() for x in o["only"].split(",") if x.strip()} or None
        rc = run(out, data.data_dir(), only, ai=not o["no_ai"], min_free_mb=getattr(settings, "OWNERSHIP_MIN_FREE_MB", 1500))
        if rc:
            raise CommandError(f"some steps failed: see python manage.py ownership_update --status")
