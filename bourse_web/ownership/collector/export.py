"""Data folder the web pages read (OWNERSHIP_DATA_DIR, default data/ownership of the web project), from the collector's
working folder.

    python -m ownership.collector.export [--out test4] [--to <data folder>] [--archive DIR]

Writes only what the app reads (~240 MB): graph (nodes, edges, dated periods, listed pairs, merged names, audit
networks), prices (needed columns), dividends, publication calendar, market index, contagion pass-through and shocks
with causes, fund positions, Official Gazette events of the graph's companies, the document search index and the ids
of the documents already read for the graph (ask/read_ids.json), exchange aliases + manifest.json (date, graph version, files with sha256). Built in <to>.new, then swapped in at once (a running
web app never sees half a folder; it reloads by itself when the graph files change). --archive also writes
ownership_data_<date>.tar.gz for the team (they install it with `python manage.py ownership_data install <file>`).
Run by the weekly update (ownership.collector.weekly) after graph_tables and by the automatic cycle after its refresh.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tarfile
import time
from pathlib import Path

import pandas as pd

WEB = Path(__file__).resolve().parents[2]          # the web project (manage.py)


def data_dir() -> Path:
    """Where the pages read their data: OWNERSHIP_DATA_DIR (environment or the project's .env), else data/ownership."""
    from ownership.engine.ask.agent import load_env
    load_env(WEB)
    return Path(os.environ.get("OWNERSHIP_DATA_DIR") or WEB / "data" / "ownership")


COPY = ["graph/nodes.csv", "graph/edges.csv", "graph/listed_links.csv", "graph/edge_periods.csv", "graph/merged_nodes.csv",
        "bvmt/calendar_dividends.csv", "bvmt/dividends_history.csv", "bvmt/disclosure_calendar.csv",
        "bvmt/adjustment_factors.csv", "contagion/passthrough.csv", "contagion/shocks_down.csv", "contagion/shocks_up.csv",
        "contagion/shock_causes.csv", "cmf/fund_positions_by_stock.csv", "ask/aliases.json", "ask/docs.sqlite"]
PRICE_COLS = ["date", "security_id", "name", "market", "ref_price", "open", "high", "low", "close", "volume", "trades",
              "turnover_tnd", "flag", "source"]


def tunindex(out: Path) -> pd.DataFrame:
    """TUNINDEX daily (same sources as ownership.engine.contagion.panel): devises history, then the exchange's 2025-26 data files."""
    idx = pd.Series(dtype=float)
    dv = out / "bvmt" / "index_history_devises.csv"
    if dv.exists():
        d = pd.read_csv(dv)
        idx = d[d["index"] == "TUNINDEX"].set_index("date").value_tnd.astype(float)
    rec = sorted((out / "bvmt" / "histdata" / "history" / "indices_recap__data").glob("*.csv"))
    if rec:
        r = pd.concat([pd.read_csv(f, usecols=["date", "indexName", "currentIndex"]) for f in rec])
        r = r[r.indexName == "TUNINDEX"].drop_duplicates("date", keep="last").set_index("date").currentIndex.astype(float)
        idx = pd.concat([idx, r[~r.index.isin(idx.index)]]).sort_index()
    return idx.rename("value").rename_axis("date").reset_index()


def audit_networks() -> list[str]:
    from ownership.collector.scrapers.bvmt_pricehist import key
    from ownership.collector.scrapers.graph_tables import AUDIT_NETWORK, org_key
    return sorted({"ORG:" + org_key(key(n)) for _, n in AUDIT_NETWORK})


def read_ids(out: Path) -> dict:
    """Documents already read for the graph (the assistant reads the others on the spot): JORT notice ids (without the
    piece suffix #k) and report page ids, from every LLM run of the automatic cycle's tasks."""
    from ownership.collector.auto.tasks import TASKS
    jort = TASKS["jort"](out, log=lambda *a: None).done_ids()
    reports = TASKS["reports"](out, log=lambda *a: None).done_ids()
    return {"jort": sorted({d.split("#")[0] for d in jort}), "reports": sorted(reports)}


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def export(out: Path, to: Path, log=print) -> Path:
    tmp = to.with_name(to.name + ".new")
    shutil.rmtree(tmp, ignore_errors=True)
    for rel in COPY:
        src = out / rel
        if not src.exists():
            log(f"missing (skipped): {rel}")
            continue
        (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, tmp / rel)
    (tmp / "bvmt").mkdir(parents=True, exist_ok=True)
    p = pd.read_csv(out / "bvmt" / "prices_history_plus.csv", low_memory=False, usecols=lambda c: c in PRICE_COLS)
    p.to_csv(tmp / "bvmt" / "prices_history_plus.csv", index=False)
    tunindex(out).to_csv(tmp / "bvmt" / "tunindex.csv", index=False)
    (tmp / "graph" / "audit_networks.json").write_text(json.dumps(audit_networks()), encoding="utf-8")
    (tmp / "ask").mkdir(exist_ok=True)
    (tmp / "ask" / "read_ids.json").write_text(json.dumps(read_ids(out)), encoding="utf-8")
    nodes = pd.read_csv(out / "graph" / "nodes.csv", dtype=str, keep_default_na=False, low_memory=False)
    ius = {x.lstrip("0") for x in nodes.rne_iu if x}
    ev = pd.read_csv(out / "jort" / "company_events.csv", dtype=str, keep_default_na=False,
                     usecols=["unique_id", "event", "stage", "published", "capital_tnd", "notice_id", "notice_url"])
    (tmp / "jort").mkdir(exist_ok=True)
    ev[ev.unique_id.str.lstrip("0").isin(ius)].to_csv(tmp / "jort" / "company_events.csv", index=False)
    from ownership.collector.scrapers.graph_versions import versions
    vs = versions(out)
    edges_mtime = (out / "graph" / "edges.csv").stat().st_mtime
    files = {str(f.relative_to(tmp)): {"bytes": f.stat().st_size, "sha256": sha(f)} for f in sorted(tmp.rglob("*")) if f.is_file()}
    man = {"exported": time.strftime("%Y-%m-%d %H:%M"), "graph_built": time.strftime("%Y-%m-%d %H:%M", time.localtime(edges_mtime)),
           "graph_version": vs[-1].name if vs else "", "last_price_day": str(p.date.max()), "nodes": len(nodes),
           "edges": len(pd.read_csv(tmp / "graph" / "edges.csv", usecols=["src"])), "files": files}
    (tmp / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    old = to.with_name(to.name + ".old")
    shutil.rmtree(old, ignore_errors=True)
    if to.exists():
        to.rename(old)
    tmp.rename(to)
    shutil.rmtree(old, ignore_errors=True)
    log(f"web app data -> {to} ({sum(v['bytes'] for v in files.values()) / 1e6:.0f} MB, {len(files)} files, "
        f"graph {man['graph_version'] or man['graph_built']})")
    return to


def archive(to: Path, dest: Path, log=print) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    a = dest / f"ownership_data_{time.strftime('%Y%m%d')}.tar.gz"
    with tarfile.open(a, "w:gz") as t:
        t.add(to, arcname="ownership")
    log(f"archive for the team -> {a} ({a.stat().st_size / 1e6:.0f} MB)")
    return a


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="test4")
    ap.add_argument("--to", default=None, help="default: data_dir()")
    ap.add_argument("--archive", default=None, help="also write ownership_data_<date>.tar.gz into this folder")
    a = ap.parse_args()
    to = export(Path(a.out), Path(a.to) if a.to else data_dir())
    if a.archive:
        archive(to, Path(a.archive))


if __name__ == "__main__":
    main()
