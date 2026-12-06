"""The three LLM jobs that new documents can need, each: how to find the items never read, which Kaggle notebook reads them,
where its result goes, and how the result is imported (with every check, as for the manual sessions).

  jort     JORT notices about our companies (refreshed by the weekly job: jort split + jort_match) -> company links
  reports  annual-report / statement pages (new texts in test4/filings_text or cmf/text_ef)          -> company links
  causes   price shocks with documents (new prices -> ownership.engine.contagion.study -> ownership.engine.contagion.news build)      -> shock causes

New items = the queue rebuilt from today's inputs minus every item answered in ANY earlier run (manual sessions + automatic
cycles), so nothing is ever read twice and nothing done is lost. The remaining-items queue is kept next to the earlier ones
(same naming, `..._remaining_<date>_auto.jsonl.gz`): the notebooks take the newest such file, the imports read them all.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import re
import os
import subprocess
import sys
from pathlib import Path

WEB = Path(__file__).resolve().parents[3]          # the web project: `python -m ownership....` works from anywhere with it


def _sh(args: list[str], log, cwd: Path | None = None) -> None:
    """One step as its own process, in the current folder (so relative --out paths mean the same) with the web project
    on the import path."""
    log("$ python -m " + " ".join(args))
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(WEB), os.environ.get("PYTHONPATH")]))}
    r = subprocess.run([sys.executable, "-m", *args], cwd=cwd, env=env, capture_output=True, text=True)
    tail = ((r.stdout or "") + (r.stderr or "")).strip().splitlines()[-6:]
    for line in tail:
        log("    " + line)
    if r.returncode != 0:
        raise RuntimeError(f"step failed: python -m {' '.join(args[:2])}")


def _read_queue(p: Path) -> list[dict]:
    op = gzip.open if p.suffix == ".gz" else open
    with op(p, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_queue(items: list[dict], dest: Path) -> None:
    """Two balanced parts (one per T4), by text length, longest first."""
    size = [0, 0]
    for it in sorted(items, key=lambda r: -len(r.get("text", ""))):
        k = 0 if size[0] <= size[1] else 1
        it["part"] = k
        size[k] += len(it.get("text", ""))
    items.sort(key=lambda r: (r.get("priority", 9), r.get("id", "")))
    with gzip.open(dest, "wt", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")


def _text_key(t: str) -> str:
    return hashlib.sha1(re.sub(r"\s+", " ", t or "").strip().encode()).hexdigest()


class Task:
    name = ""
    slug = ""                  # Kaggle notebook (kernel) name
    queue_prefix = ""          # what the notebook looks for in its input
    zip_name = ""              # what the notebook writes
    folder = ""                # where the queues live (under <out>)
    kaggle_dir = ""            # where run zips are kept (under <out>)

    def __init__(self, out: Path, log=print):
        self.out, self.log = Path(out), log

    # runs of every session so far, oldest first (the manual ones, then the automatic ones)
    def runs(self) -> list[Path]:
        d = self.out / self.kaggle_dir
        manual = sorted(d.glob(self.manual_glob), key=lambda p: [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", p.name)])
        return manual + sorted(d.glob(f"{self.zip_name[:-4]}_auto_*.zip"))

    manual_glob = ""

    def done_ids(self) -> set[str]:
        from ownership.collector.extract.import_llm import records
        done = set()
        for src in self.runs():
            for line in records(src):
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not r.get("error"):
                    done.add(r["id"])
        return done

    def earlier_queues(self) -> list[Path]:
        d = self.out / self.folder
        first = d / f"{self.queue_prefix.replace('_remaining_', '')}.jsonl.gz"
        return ([first] if first.exists() else []) + sorted(d.glob(f"{self.queue_prefix}*.jsonl.gz"))

    def rebuild(self, work: Path) -> Path:
        raise NotImplementedError

    def inputs(self) -> list[Path]:
        """Files whose change can bring new items ([] = always rebuild)."""
        return []

    def fingerprint(self) -> str:
        n = m = 0
        for p in self.inputs():
            for f in ([p] if p.is_file() else p.rglob("*") if p.exists() else []):
                if f.is_file():
                    n += 1
                    m = max(m, int(f.stat().st_mtime))
        return f"{n}:{m}" if self.inputs() else ""

    def plan(self, tag: str, work: Path, keep: bool = True) -> tuple[Path | None, int]:
        """Rebuild the queue from today's inputs; keep the items never answered. Returns (remaining queue, n items)."""
        fp_file = self.out / "auto" / "fingerprints.json"
        fps = json.loads(fp_file.read_text()) if fp_file.exists() else {}
        fp = self.fingerprint()
        if fp and fps.get(self.name) == fp:
            self.log(f"[{self.name}] inputs unchanged since the last check: nothing new")
            return None, 0
        new = self.rebuild(work)
        done = self.done_ids()
        done_text = set()                      # the same text under another id (e.g. a page kept from another copy)
        for q in self.earlier_queues():
            for it in _read_queue(q):
                if it["id"] in done:
                    done_text.add(_text_key(it.get("text", "")))
        items = [it for it in _read_queue(new) if it["id"] not in done and _text_key(it.get("text", "")) not in done_text]
        self.log(f"[{self.name}] {len(items):,} item(s) never read (rebuilt queue minus {len(done):,} answered in "
                 f"{len(self.runs())} earlier run(s))")
        if fp and keep:                          # remembered only once the items are queued for real
            fps[self.name] = fp
            fp_file.write_text(json.dumps(fps))
        if not items:
            return None, 0
        dest = (self.out / self.folder if keep else work) / f"{self.queue_prefix}{tag}_auto.jsonl.gz"
        write_queue(items, dest)
        return dest, len(items)

    def notebook(self) -> Path:
        raise NotImplementedError

    def import_results(self) -> None:
        raise NotImplementedError


class Jort(Task):
    name, slug = "jort", "bourse-auto-jort"
    queue_prefix, zip_name, folder, kaggle_dir = "jort_queue_remaining_", "llm_full.zip", "llm_full", "llm_full/kaggle"
    manual_glob = "llm_full_session*.zip"

    def rebuild(self, work):
        p = work / "jort_build.jsonl.gz"
        _sh(["ownership.collector.extract.build_queue", "--selected", str(self.out / "jort" / "selected.jsonl"), "--out", str(p)], self.log)
        return p

    def notebook(self):
        from ownership.collector.extract import make_full_notebook
        make_full_notebook.main()
        return Path(make_full_notebook.__file__).with_name("kaggle_llm_jort_full.ipynb")

    def import_results(self):
        _sh(["ownership.collector.extract.import_llm", "--runs", *map(str, self.runs()), "--queue", *map(str, self.earlier_queues()),
             "--out", str(self.out / self.folder), "--notices", str(self.out / "jort" / "notices.jsonl")], self.log)


class Reports(Task):
    name, slug = "reports", "bourse-auto-reports"
    queue_prefix, zip_name, folder, kaggle_dir = "report_queue_remaining_", "llm_reports.zip", "llm_reports", "llm_reports/kaggle"
    manual_glob = "llm_reports_session*.zip"

    def inputs(self):
        o = self.out
        return [o / "cmf" / "text_ef", o / "ocr_backfill" / "docs.csv", o / "bvmt" / "filings_index.csv",
                *[o / "filings_text" / d for d in ("etats_financiers_annuels", "rapport_annuel_gestion", "post_assemblee",
                                                   "etats_financiers")]]

    def rebuild(self, work):
        p = work / "report_build.jsonl.gz"
        o = self.out
        _sh(["ownership.collector.extract.build_report_queue", "--cmf", str(o / "cmf" / "text_ef"), "--filings", str(o / "filings_text"),
             "--index", str(o / "bvmt" / "filings_index.csv"), "--ocr", str(o / "ocr_backfill"), "--out", str(p)], self.log)
        return p

    def notebook(self):
        from ownership.collector.extract import make_reports_notebook
        make_reports_notebook.main()
        return Path(make_reports_notebook.__file__).with_name("kaggle_llm_reports.ipynb")

    def import_results(self):
        _sh(["ownership.collector.extract.import_llm", "--runs", *map(str, self.runs()), "--queue", *map(str, self.earlier_queues()),
             "--out", str(self.out / self.folder)], self.log)


class Causes(Task):
    name, slug = "causes", "bourse-auto-causes"
    queue_prefix, zip_name, folder, kaggle_dir = "shock_queue_remaining_", "llm_causes.zip", "contagion/news", "contagion/news/kaggle"
    manual_glob = "llm_causes.zip"

    def done_ids(self):
        from ownership.engine.contagion.news import read_runs
        return set(read_runs(self.runs()))

    def earlier_queues(self):
        return []                                # the shock texts are rebuilt each time (ownership.engine.contagion.news build)

    def rebuild(self, work):
        _sh(["ownership.engine.contagion.study", "--out", str(self.out)], self.log)          # shocks up to the newest prices
        _sh(["ownership.engine.contagion.news", "build", "--out", str(self.out)], self.log)  # their documents -> shock_queue.jsonl.gz
        return self.out / self.folder / "shock_queue.jsonl.gz"

    def notebook(self):
        from ownership.engine.contagion import make_news_notebook
        make_news_notebook.main()
        return Path(make_news_notebook.__file__).with_name("kaggle_llm_causes.ipynb")

    def import_results(self):
        _sh(["ownership.engine.contagion.news", "import", "--out", str(self.out), "--runs", *map(str, self.runs())], self.log)


TASKS = {t.name: t for t in (Jort, Reports, Causes)}
