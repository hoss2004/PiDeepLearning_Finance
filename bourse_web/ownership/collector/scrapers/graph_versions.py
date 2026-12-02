"""Dated versions of the graph: every build is kept, two builds can be compared, an earlier one can be put back.

    python -m ownership.collector.scrapers.graph_versions save    [--out test4] [--label weekly]     copy of the current graph (graph_tables does it)
    python -m ownership.collector.scrapers.graph_versions list    [--out test4]
    python -m ownership.collector.scrapers.graph_versions diff    [A] [B]   (default: the two newest)  what changed: nodes, links by kind / source,
                                                                                    listed pairs, links that ended / started
    python -m ownership.collector.scrapers.graph_versions restore <version>                          put that graph back (the current one is saved first)
    python -m ownership.collector.scrapers.graph_versions archive [--remote cloudera-node:/home/yoyo/B/bourse_test4/graph_versions]

A version = <out>/graph/versions/<YYYY-MM-DD_HHMMSS>[_label]/ with nodes / edges / edge_periods / listed_links / merged_nodes
(gzip, ~3.5 MB) + graph_report.txt + manifest.json (counts, sha256 of each file). The newest KEEP versions stay on this
machine; `archive` copies the older ones to the storage machine (sha256 checked) before removing them here. A build
identical to the newest version (same sha256 of edges and nodes) is not saved again.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import time
from collections import Counter
from pathlib import Path

import pandas as pd

FILES = ["nodes.csv", "edges.csv", "edge_periods.csv", "listed_links.csv", "merged_nodes.csv"]
KEEP = 12


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def versions(out: Path) -> list[Path]:
    d = out / "graph" / "versions"
    return sorted(p for p in d.iterdir() if p.is_dir() and (p / "manifest.json").exists()) if d.exists() else []


def save(out: Path, label: str = "", suffix: str = "", when: str | None = None) -> Path | None:
    """Copy the current graph files (or the ones named <file><suffix>.csv) into a new version folder."""
    g = out / "graph"
    src = {f: g / (f[:-4] + suffix + ".csv") for f in FILES}
    if not src["edges.csv"].exists():
        raise SystemExit(f"no graph in {g}")
    sha = {f: _sha(p) for f, p in src.items() if p.exists()}
    old = versions(out)
    if old:
        m = json.loads((old[-1] / "manifest.json").read_text())
        if m["sha256"].get("edges.csv") == sha["edges.csv"] and m["sha256"].get("nodes.csv") == sha.get("nodes.csv"):
            print(f"graph unchanged since version {old[-1].name}: not saved again")
            return None
    stamp = when or time.strftime("%Y-%m-%d_%H%M%S", time.localtime(src["edges.csv"].stat().st_mtime))
    dest = g / "versions" / (stamp + (f"_{label}" if label else ""))
    dest.mkdir(parents=True, exist_ok=True)
    counts = {}
    for f, p in src.items():
        if not p.exists():
            continue
        with open(p, "rb") as fi, gzip.open(dest / (f + ".gz"), "wb", compresslevel=6) as fo:
            shutil.copyfileobj(fi, fo)
        with open(p, "rb") as fi:
            counts[f] = max(0, sum(1 for _ in fi) - 1)
    lp = pd.read_csv(src["listed_links.csv"], dtype=str, keep_default_na=False, usecols=["a", "b"])
    counts["listed_pairs"] = len({tuple(sorted(x)) for x in zip(lp.a, lp.b)})
    rep = g / ("graph_report" + suffix + ".txt")
    if rep.exists():
        shutil.copy(rep, dest / "graph_report.txt")
    (dest / "manifest.json").write_text(json.dumps({"version": dest.name, "saved": time.strftime("%Y-%m-%d %H:%M"),
                                                    "label": label, "rows": counts, "sha256": sha}, indent=1))
    print(f"graph version saved: {dest} ({sum(p.stat().st_size for p in dest.glob('*.gz')) / 1e6:.1f} MB)")
    return dest


def _read(v: Path, f: str) -> pd.DataFrame:
    return pd.read_csv(v / (f + ".gz"), dtype=str, keep_default_na=False, low_memory=False)


def diff(a: Path, b: Path, limit: int = 15) -> list[str]:
    """What changed from version a to version b."""
    out = [f"graph {a.name} -> {b.name}"]
    na, nb = _read(a, "nodes.csv"), _read(b, "nodes.csv")
    ia, ib = set(na.node_id), set(nb.node_id)
    name = dict(zip(nb.node_id, nb.name)) | {k: v for k, v in zip(na.node_id, na.name) if k not in ib}
    out.append(f"nodes {len(ia):,} -> {len(ib):,}: +{len(ib - ia):,} new, -{len(ia - ib):,} gone "
               f"(merged or removed; see merged_nodes)")
    ea, eb = _read(a, "edges.csv"), _read(b, "edges.csv")
    key = ["src", "dst", "type", "value", "date", "source", "evidence"]
    ka, kb = set(map(tuple, ea[key].values)), set(map(tuple, eb[key].values))
    add, rem = kb - ka, ka - kb
    out.append(f"links {len(ka):,} -> {len(kb):,}: +{len(add):,} new, -{len(rem):,} gone")
    for title, s in (("new links by kind", add), ("gone links by kind", rem)):
        if s:
            out.append(f"  {title}: " + ", ".join(f"{k} {v:,}" for k, v in Counter(x[2] for x in s).most_common(8)))
    if add:
        out.append("  new links by source: " + ", ".join(f"{k} {v:,}" for k, v in Counter(x[5] for x in add).most_common(6)))
    if "status" in ea and "status" in eb:                     # same record, status changed (a tie ended / restarted)
        sa = {tuple(r[:7]): r[7] for r in ea[key + ["status"]].values}
        ch = Counter((sa[tuple(r[:7])] or "unknown", r[7] or "unknown") for r in eb[key + ["status"]].values
                     if tuple(r[:7]) in sa and sa[tuple(r[:7])] != r[7])
        if ch:
            out.append("  status changes: " + ", ".join(f"{x} -> {y} {n:,}" for (x, y), n in ch.most_common(6)))
    la, lb = _read(a, "listed_links.csv"), _read(b, "listed_links.csv")
    pa = {tuple(sorted((r.a, r.b))) for r in la.itertuples()}
    pb = {tuple(sorted((r.a, r.b))) for r in lb.itertuples()}
    out.append(f"listed pairs {len(pa):,} -> {len(pb):,}: +{len(pb - pa)}, -{len(pa - pb)}")
    for sign, s in (("+", pb - pa), ("-", pa - pb)):
        for x, y in sorted(s, key=lambda t: (name.get(t[0], t[0]), name.get(t[1], t[1])))[:limit]:
            out.append(f"  {sign} {name.get(x, x)} — {name.get(y, y)}")
        if len(s) > limit:
            out.append(f"  {sign} … {len(s) - limit} more")
    return out


def restore(out: Path, v: Path) -> None:
    save(out, label="before_restore")
    g = out / "graph"
    for f in FILES:
        z = v / (f + ".gz")
        if z.exists():
            with gzip.open(z, "rb") as fi, open(g / f, "wb") as fo:
                shutil.copyfileobj(fi, fo)
    if (v / "graph_report.txt").exists():
        shutil.copy(v / "graph_report.txt", g / "graph_report.txt")
    print(f"graph {v.name} restored into {g} (the replaced one is kept as a version). Rebuild the front ends: "
          f"python -m webapp.build; python -m ownership.engine.guide --out {out}; python -m ownership.engine.ask index --out {out}")


def archive(out: Path, remote: str, keep: int = KEEP) -> None:
    """Older versions -> the storage machine (tar over ssh, sha256 compared), then removed here."""
    host, _, path = remote.partition(":")
    for v in versions(out)[:-keep]:
        files = sorted(p.name for p in v.iterdir())
        local = {f: _sha(v / f) for f in files}
        subprocess.run(["ssh", "-o", "ClearAllForwardings=yes", host, f"mkdir -p {path}"], check=True)
        tar = subprocess.Popen(["tar", "-cf", "-", "-C", str(v.parent), v.name], stdout=subprocess.PIPE)
        subprocess.run(["ssh", "-o", "ClearAllForwardings=yes", host, f"tar -xf - -C {path}"], stdin=tar.stdout, check=True)
        tar.wait()
        r = subprocess.run(["ssh", "-o", "ClearAllForwardings=yes", host, f"cd {path}/{v.name} && sha256sum *"],
                           capture_output=True, text=True, check=True)
        remote_sha = {ln.split()[1]: ln.split()[0] for ln in r.stdout.splitlines() if ln.strip()}
        if remote_sha == local:
            shutil.rmtree(v)
            print(f"archived {v.name} -> {remote}")
        else:
            print(f"!!! {v.name}: copy on {host} differs, kept here")


REMOTE = "cloudera-node:/home/yoyo/B/bourse_test4/graph_versions"     # the owner's storage machine (LAN)


def after_build(out: Path, label: str = "") -> None:
    """Called at the end of graph_tables: save the new graph, keep the newest KEEP versions here (older ones archived
    to the storage machine when reachable, else kept)."""
    try:
        save(out, label)
        remote = os.environ.get("OWNERSHIP_ARCHIVE_REMOTE",
                                REMOTE if Path("move_to_remote.sh").exists() else "")   # owner's storage machine
        if len(versions(out)) > KEEP and remote:
            try:
                archive(out, remote)
            except Exception as e:                    # storage machine off: keep them here, archive next time
                print(f"graph versions: archive skipped ({e})")
    except Exception as e:                            # never break a graph build
        print(f"graph versions: not saved ({e})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["save", "list", "diff", "restore", "archive"])
    ap.add_argument("names", nargs="*")
    ap.add_argument("--out", default="test4")
    ap.add_argument("--label", default="")
    ap.add_argument("--suffix", default="", help="save: files named <file><suffix>.csv (e.g. _before_merge)")
    ap.add_argument("--when", help="save: version date YYYY-MM-DD_HHMMSS (default: the files' date)")
    ap.add_argument("--remote", default=REMOTE)
    a = ap.parse_args()
    out = Path(a.out)
    vs = versions(out)
    pick = lambda n: next((v for v in vs if v.name.startswith(n)), None) or SystemExit(f"no version {n}")
    if a.cmd == "save":
        save(out, a.label, a.suffix, a.when)
    elif a.cmd == "list":
        for v in vs:
            m = json.loads((v / "manifest.json").read_text())
            r = m["rows"]
            print(f"{v.name:40} nodes {r.get('nodes.csv', 0):>7,}  links {r.get('edges.csv', 0):>7,}  "
                  f"listed pairs {r.get('listed_pairs', '?'):>5}")
    elif a.cmd == "diff":
        if len(vs) < 2 and len(a.names) < 2:
            raise SystemExit("need two versions")
        x, y = (pick(a.names[0]), pick(a.names[1])) if len(a.names) == 2 else (vs[-2], vs[-1])
        for v in (x, y):
            if isinstance(v, SystemExit):
                raise v
        print("\n".join(diff(x, y)))
    elif a.cmd == "restore":
        v = pick(a.names[0]) if a.names else SystemExit("which version?")
        if isinstance(v, SystemExit):
            raise v
        restore(out, v)
    else:
        archive(out, a.remote)


if __name__ == "__main__":
    main()
