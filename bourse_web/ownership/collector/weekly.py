"""The weekly update: collect what is new on the sources, rebuild the graph and the search index, refresh the data
folder the pages read, then (when a Kaggle token is set) let the AI read the new documents and rebuild again.

    python -m ownership.collector.weekly --out <working folder> [--to <data folder>] [--only step,step] [--no-ai]
    python manage.py ownership_update            (the same, with the folders from the Django settings)

<out> = the collector's working folder (downloaded files, parsed tables, AI answers, graph): it must hold the earlier
runs' files (the copy of the full collection), each run only adds what is new. Every step runs as its own process;
a failed step is logged and the next ones still run (each step reads the files the earlier runs left). One run at a
time (lock file); nothing is downloaded when the disk has less than --min-free-mb. Log: <out>/logs/weekly_<time>.log;
summary of the last run: <out>/logs/last_update.json (shown to the operator in the admin).
"""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

WEB = Path(__file__).resolve().parents[2]
S = "ownership.collector.scrapers."


def _age_days(p: Path) -> float:
    return (time.time() - p.stat().st_mtime) / 86400 if p.exists() else 1e9


def _snapshot_age(out: Path) -> float:
    snaps = sorted((out / "bvmt" / "issuer_snapshots").glob("*/"))
    if not snaps:
        return 1e9
    try:
        return (dt.date.today() - dt.date.fromisoformat(snaps[-1].name)).days
    except ValueError:
        return 1e9


def steps(out: Path, to: Path, ai: bool, move: bool) -> list[tuple[str, list[str], bool]]:
    """(name, `python -m` arguments, run it?) in order."""
    o = ["--out", str(out)]
    today = dt.date.today()
    since = (today - dt.timedelta(days=21)).isoformat()
    years = f"{(today - dt.timedelta(days=31)).year}-{today.year}"
    snap_old = _snapshot_age(out) >= 28
    kaggle = bool(os.environ.get("KAGGLE_API_TOKEN")) or (Path.home() / ".kaggle" / "access_token").exists() \
        or (Path.home() / ".kaggle" / "kaggle.json").exists()
    return [
        ("bulletins", [S + "bvmt", "bulletins", *o, "--since", since], True),        # daily bulletins, last 3 weeks
        ("prices", [S + "bvmt", "prices", *o], True),
        ("exchange data files", [S + "bvmt_histdata", *o], True),
        ("ownership filings", [S + "bvmt", "filings", *o, "--categories", "1"], True),
        ("report filings", [S + "bvmt", "filings", *o, "--categories", "3312,1523,1524"], True),
        ("report texts", [S + "filings_text", *o] + (["--move"] if move else []), True),
        ("issuer pages", [S + "bvmt", "issuers", *o], snap_old),                       # every 4 weeks
        ("issuer changes", [S + "bvmt", "diff", *o], snap_old),
        ("dividends and meetings", [S + "bvmt", "calendar", *o], True),
        ("bulletin notices", [S + "bvmt_bulletin_notices", *o], True),
        ("threshold declarations", [S + "bvmt_thresholds", *o], True),
        ("insider declarations", [S + "bvmt_insiders", *o], True),
        ("names to securities", [S + "bvmt_link", *o], True),
        ("corporate actions", [S + "corporate_actions", *o], True),
        ("publication calendar", [S + "disclosure_calendar", *o], True),
        ("gazette issues", [S + "jort", "issues", *o, "--years", years, "--from-catalog", "--delay", "2.5"], True),
        ("gazette texts", [S + "jort", "fetch", *o, "--years", years, "--no-view", "--delay", "2.5"], True),
        ("gazette notices", [S + "jort", "split", *o], True),
        ("company closures", [S + "jort_events", *o], True),
        ("gazette notices about the companies", [S + "jort_match", *o], True),
        ("ilboursa prices", [S + "ilboursa", "histos", *o, "--refresh-days", "30"], True),
        ("ilboursa headlines", [S + "ilboursa", "news", *o], True),
        ("ilboursa tables", [S + "ilboursa", "build", *o], True),
        ("price panel", [S + "price_panel", *o], True),
        ("GLEIF parents", [S + "gleif", *o], _age_days(out / "gleif" / "entities.csv") >= 28),   # monthly
        ("graph", [S + "graph_tables", *o], True),
        ("search index", ["ownership.engine.ask", "index", *o], True),
        ("data folder", ["ownership.collector.export", *o, "--to", str(to)], True),
        # new notices / report pages / price shocks -> AI on Kaggle -> import -> graph, index and data folder again
        ("AI reading (Kaggle)", ["ownership.collector.auto", "run", *o], ai and kaggle),
    ]


def run(out: Path, to: Path, only: set[str] | None = None, ai: bool = True, move: bool = False,
        min_free_mb: int = 1500, log_to_stdout: bool = True) -> int:
    out, to = out.resolve(), to.resolve()
    (out / "logs").mkdir(parents=True, exist_ok=True)
    lock = open(out / "logs" / ".weekly.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("another update is still running: nothing done")
        return 0
    log_path = out / "logs" / f"weekly_{time.strftime('%Y-%m-%d_%H%M')}.log"
    logf = open(log_path, "a", encoding="utf-8")

    def log(msg: str) -> None:
        line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {msg}"
        logf.write(line + "\n")
        logf.flush()
        if log_to_stdout:
            print(line, flush=True)

    free = shutil.disk_usage(out).free // 2**20
    summary = {"started": time.strftime("%Y-%m-%d %H:%M"), "out": str(out), "to": str(to), "log": str(log_path),
               "free_mb_before": free, "steps": []}
    log(f"=== weekly update, out={out}, data folder={to}, free disk {free} MB")
    if free < min_free_mb:
        log(f"!!! less than {min_free_mb} MB free: nothing downloaded")
        summary.update(finished=time.strftime("%Y-%m-%d %H:%M"), failed=["disk full"])
        (out / "logs" / "last_update.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
        return 1
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(WEB), os.environ.get("PYTHONPATH")]))}
    failed = []
    for name, args, due in steps(out, to, ai, move):
        if only and name not in only and args[0].rsplit(".", 1)[-1] not in only:
            continue
        if not due:
            summary["steps"].append({"step": name, "status": "not due"})
            continue
        log(f"=== {name}: python -m {' '.join(args)}")
        t0 = time.time()
        p = subprocess.Popen([sys.executable, "-m", *args], cwd=Path.cwd(), env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            logf.write(line)
        logf.flush()
        ok = p.wait() == 0
        if not ok:
            failed.append(name)
            log(f"!!! failed ({p.returncode}): {name}")
        summary["steps"].append({"step": name, "status": "ok" if ok else "failed", "seconds": round(time.time() - t0)})
    summary.update(finished=time.strftime("%Y-%m-%d %H:%M"), failed=failed,
                   free_mb_after=shutil.disk_usage(out).free // 2**20)
    (out / "logs" / "last_update.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    log(f"=== done, failed: {', '.join(failed) or 'none'}")
    return 1 if failed else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="the collector's working folder")
    ap.add_argument("--to", default=None, help="the data folder the pages read (default: OWNERSHIP_DATA_DIR / data/ownership)")
    ap.add_argument("--only", default="", help="comma-separated step names or module names (e.g. graph_tables,export)")
    ap.add_argument("--no-ai", action="store_true", help="skip the AI reading on Kaggle")
    ap.add_argument("--move", action="store_true", help="move report PDFs to the storage machine (owner's LAN only)")
    ap.add_argument("--min-free-mb", type=int, default=1500)
    a = ap.parse_args()
    from ownership.collector.export import data_dir
    from ownership.engine.ask.agent import load_env
    load_env(Path.cwd())
    load_env(WEB)
    only = {x.strip() for x in a.only.split(",") if x.strip()} or None
    sys.exit(run(Path(a.out), Path(a.to) if a.to else data_dir(), only, not a.no_ai, a.move, a.min_free_mb))


if __name__ == "__main__":
    main()
