"""The ownership app's data folder (settings.OWNERSHIP_DATA_DIR).

    python manage.py ownership_data check              what is installed (date, graph version, files present / missing)
    python manage.py ownership_data install FILE       install a data archive (ownership_data_<date>.tar.gz)

The archive is made by the data owner; installing replaces the folder at once (the running server reloads by itself).
"""
import hashlib
import shutil
import tarfile
import tempfile
from pathlib import Path

from django.core.management.base import BaseCommand, CommandError

from ownership import data

NEEDED = ["graph/nodes.csv", "graph/edges.csv", "graph/listed_links.csv", "graph/edge_periods.csv",
          "bvmt/prices_history_plus.csv", "contagion/passthrough.csv", "ask/docs.sqlite", "ask/read_ids.json",
          "manifest.json"]


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class Command(BaseCommand):
    help = "Check or install the data folder of the ownership app."

    def add_arguments(self, p):
        p.add_argument("action", choices=["check", "install"])
        p.add_argument("file", nargs="?", help="archive to install")
        p.add_argument("--verify", action="store_true", help="check: also compare every file with its sha256")

    def handle(self, *args, action, file, verify, **kw):
        if action == "install":
            self.install(Path(file) if file else None)
        self.show(verify)

    def show(self, verify: bool):
        d = data.data_dir()
        m = data.manifest()
        self.stdout.write(f"data folder: {d}")
        if not m:
            self.stdout.write(self.style.WARNING("no data installed (manage.py ownership_data install <archive>)"))
            return
        self.stdout.write(f"exported {m.get('exported')}, graph version {m.get('graph_version')}, "
                          f"{m.get('nodes')} entities, {m.get('edges')} link records, prices to {m.get('last_price_day')}")
        missing = [f for f in NEEDED if not (d / f).exists()]
        bad = [f for f, x in m.get("files", {}).items() if verify and (not (d / f).exists() or _sha(d / f) != x["sha256"])]
        if missing or bad:
            raise CommandError(f"missing: {missing}; damaged: {bad}")
        self.stdout.write(self.style.SUCCESS("ok" + (" (every file verified)" if verify else "")))

    def install(self, file: Path | None):
        if not file or not file.exists():
            raise CommandError("give the archive file: manage.py ownership_data install ownership_data_<date>.tar.gz")
        dest = data.data_dir()
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp, tarfile.open(file, "r:gz") as t:
            for mbr in t.getmembers():                  # only plain files and folders under ownership/
                if not (mbr.isfile() or mbr.isdir()) or not (mbr.name == "ownership" or mbr.name.startswith("ownership/")) \
                        or ".." in Path(mbr.name).parts:
                    raise CommandError(f"unexpected entry in the archive: {mbr.name}")
            t.extractall(tmp, filter="data")
            new = Path(tmp) / "ownership"
            if not (new / "manifest.json").exists():
                raise CommandError("not an ownership data archive (no manifest.json)")
            old = dest.with_name(dest.name + ".old")
            shutil.rmtree(old, ignore_errors=True)
            if dest.exists():
                dest.rename(old)
            new.rename(dest)
            shutil.rmtree(old, ignore_errors=True)
        data.reset()
        self.stdout.write(self.style.SUCCESS(f"installed {file.name} -> {dest}"))
