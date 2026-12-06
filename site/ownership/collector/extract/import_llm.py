"""LLM run outputs (Kaggle llm_full.zip sessions) -> one table of checked links per JORT notice, for the graph.

    python -m ownership.collector.extract.import_llm --runs test4/llm_full/session1/runs [more run folders / zips] \
        --queue test4/llm_full/jort_queue.jsonl.gz [test4/llm_full/jort_queue_remaining_*.jsonl.gz] --out test4/llm_full

Reads every runs/part*/relations.jsonl (folders or llm_full.zip files; items answered in several runs: union of their checked links), re-applies
the deterministic checks of extract/run.py (so older sessions get the newest checks; the model's answer is not changed),
maps pieces "<notice>#k" of long notices back to their notice and drops the same link found in two overlapping pieces.
Output:
  <out>/relations_all.csv   one row per kept link: notice_id, pieces, published, relation, action, subject / object (+ kind,
                            registry id, rne_iu = the 7-digit + letter RNE identifier read from the MF / IU), role,
                            counterparty, on_behalf_of, pct, shares, amount_tnd, date, quote, flags, model, fallback
  <out>/import_report.txt   items done / failed / left, links by relation, flags
scrapers/graph_tables.py turns relations_all.csv into edges (source jort_llm).
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import re
import zipfile
from collections import Counter
from pathlib import Path

from ownership.collector.extract.evaluate import header_names, match, name_key
from ownership.collector.extract.run import cells_found, check, fold, found, labelled_ids, redact_personal
from ownership.collector.extract.schema import REPORT_SOURCES

COLS = ["notice_id", "pieces", "published", "year", "ref", "events", "listed", "relation", "action", "subject", "subject_kind",
        "subject_id", "subject_rne_iu", "object", "object_kind", "object_id", "object_rne_iu", "role", "on_behalf_of",
        "counterparty", "pct", "shares", "amount_tnd", "date", "quote", "flags", "model", "fallback"]


def rne_iu(v) -> str:
    """MF / IU as printed -> RNE identifiant unique without leading zeros (graph node ids: RNE:1985G):
    "0001985GAM000" -> 1985G, "620514Y/A/M/000" -> 620514Y, "I.U : 0879018Q" -> 879018Q; an RC ("B157711996") -> ""."""
    s = re.sub(r"[^0-9A-Z]", "", str(v or "").upper())
    m = re.match(r"0*(\d{1,7})([A-Z])(?:[A-Z]{0,3}\d{0,3})?$", s)
    return f"{m.group(1)}{m.group(2)}" if m else ""


def records(src: Path):
    """relations.jsonl lines from a run folder (runs/part*/...) or an llm_full.zip."""
    if src.suffix == ".zip":
        with zipfile.ZipFile(src) as z:
            for n in sorted(z.namelist()):
                if n.endswith("relations.jsonl"):
                    for line in io.TextIOWrapper(z.open(n), encoding="utf-8"):
                        yield line
    else:
        for f in sorted(src.rglob("relations.jsonl")):
            yield from open(f, encoding="utf-8")


def current_notices(path: Path, ids: set, issues: set | None = None) -> tuple[dict, dict]:
    """notices.jsonl of the CURRENT split -> ({id: notice} for ids (and every notice of `issues`), {issue: [ids in file order]})."""
    keep, order = {}, {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            i = line[8:line.index('"', 8)] if line.startswith('{"id": "') else json.loads(line)["id"]
            iss = i.rsplit("-", 1)[0]                       # "2013-088-fr"
            order.setdefault(iss, []).append(i)
            if i in ids or (issues and iss in issues):
                n = json.loads(line)
                keep[i] = {k: n.get(k) for k in ("id", "published", "year", "ref", "events", "text")}
    return keep, order


def relocate(rows: list[dict], notices_path: Path) -> Counter:
    """JORT re-split (2026-11-15): before the IORT reference fix, a notice whose reference has a digit in the 5th place was
    glued onto the notice after it (a notice ends with its reference), so links read from that older text can come from
    the notice(s) printed BEFORE it. A link whose quote is no longer in its notice's current text moves to the notice of
    the same issue that holds it (nearest first: up to 30 before, 5 after; exact text first, then the fuzzy match of the
    checks); then duplicates are removed again."""
    stat = Counter()
    jort = [r for r in rows if not r.get("_report")]
    cur, order = current_notices(notices_path, {r["notice_id"] for r in jort})

    def has(quote, text, exact):
        tf = fold(text)
        if exact:
            return fold(quote) in tf
        return found(quote, tf) or ("|" in quote and cells_found(quote, text))

    lost = [r for r in jort if r["notice_id"] in cur and not has(r["_quote"], cur[r["notice_id"]]["text"] or "", True)]
    issues = {r["notice_id"].rsplit("-", 1)[0] for r in lost}
    more, _ = current_notices(notices_path, set(), issues)
    cur.update(more)
    stat["not_in_current_split"] = sum(r["notice_id"] not in cur for r in jort)
    for r in lost:
        own = r["notice_id"]
        seq = order.get(own.rsplit("-", 1)[0], [])
        k = seq.index(own) if own in seq else -1           # the notice ends with its reference: a missed reference glued the
        nxt = (seq[max(k - 30, 0):k][::-1] + seq[k + 1:k + 6]) if k >= 0 else []   # notice(s) BEFORE it onto it

        target = None
        for exact in (True, False):
            if exact is False and has(r["_quote"], cur[own]["text"] or "", False):
                break                                           # still (fuzzily) in its own notice
            target = next((j for j in nxt if has(r["_quote"], cur[j]["text"] or "", exact)), None)
            if target:
                break
        if not target:
            stat["kept_own_notice"] += 1
            continue
        n = cur[target]
        r.update(notice_id=target, pieces="0", published=n.get("published") or r["published"], year=n.get("year") or r["year"],
                 ref=n.get("ref") or "", events=n.get("events") if isinstance(n.get("events"), str) else ";".join(n.get("events") or []))
        r["flags"] = ";".join(f for f in (r["flags"], "moved_to_glued_notice") if f)
        r["_k"] = (target,) + r["_k"][1:]
        stat["moved"] += 1
    return stat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="run folders and / or llm_full.zip files, oldest first")
    ap.add_argument("--queue", required=True, nargs="+", help="queue file(s): the full queue, then remaining-items queues")
    ap.add_argument("--out", required=True)
    ap.add_argument("--remaining", help="also write the items not answered yet (never done + failed) to this .jsonl.gz, "
                                        "parts 0 / 1 re-balanced by text length (name it so it sorts newest: the notebook "
                                        "takes the last jort_queue_remaining_* by name)")
    ap.add_argument("--notices", help="notices.jsonl of the current JORT split: links whose quote now lies in another "
                                      "notice move there (re-split of 2026-11-15)")
    a = ap.parse_args()
    queue, alt = {}, {}
    for qf in a.queue:
        op = gzip.open if qf.endswith(".gz") else open
        for line in op(qf, "rt", encoding="utf-8"):
            if not line.strip():
                continue
            q = json.loads(line)
            if q["id"] in queue and queue[q["id"]]["text"] == q["text"]:
                continue                          # the same item again in a remaining-items queue
            if q["id"] in queue:                  # queue of 2026-11-08: 8 ids used by two different notices; the result
                alt.setdefault(q["id"], [queue[q["id"]]]).append(q)   # belongs to the text its quotes are found in
            queue[q["id"]] = q
    recs, good = {}, {}
    for src in a.runs:
        for line in records(Path(src)):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("id") in queue and (r["id"] not in recs or not r.get("error")):
                recs[r["id"]] = r
            if r.get("id") in queue and not r.get("error"):
                good.setdefault(r["id"], []).append(r)
    ok = {i: r for i, r in recs.items() if not r.get("error")}
    rows, seen, flags, union_added = [], set(), Counter(), [0]
    for item_id in sorted(ok):
        r, q = ok[item_id], queue[item_id]
        if item_id in alt:
            q = max(alt[item_id], key=lambda c: sum(check(x, fold(c["text"]), c["text"])["ok"] for x in r.get("relations") or []))
        notice = item_id.split("#")[0]
        text = q["text"]
        tf, ids = fold(text), labelled_ids(text)
        # items answered in several runs (session 2 redid session 1's items): the same model misses different links of
        # long notices from one run to the next (same answer on 76 % of 1,256 items, 70 % of links found again) and every
        # kept link has its quote in the text -> union: newest answer first, then older links it does not have
        kept, n_runs = [], 0
        for rr in reversed(good.get(item_id, [r])):
            cand = []
            for rel in rr.get("relations") or []:
                x = check(rel, tf, text, ids, report=q.get("source") in REPORT_SOURCES,
                          period=q.get("period") if q.get("source") in REPORT_SOURCES else None, topics=q.get("topics"))
                if n_runs == 0:
                    flags.update(x["flags"])
                if x["ok"]:
                    x["_model"], x["_fallback"] = rr.get("model", ""), rr.get("fallback", "")
                    cand.append(x)
            if n_runs:
                _, _, cand = match(kept, cand, [header_names(text)])
                for x in cand:
                    x["flags"] = x["flags"] + ["other_run"]
                union_added[0] += len(cand)
            kept += cand
            n_runs += 1
        for x in kept:
            k = (notice, x["relation"], x.get("action"), name_key(x.get("subject") or ""), name_key(x.get("object") or ""),
                 name_key(x.get("role") or ""), x.get("shares"), x.get("pct"))
            if k in seen:                                   # same link in two overlapping pieces of one notice
                for row in rows[::-1]:
                    if row["_k"] == k:
                        row["pieces"] += f";{item_id.partition('#')[2] or '0'}"
                        break
                continue
            seen.add(k)
            rows.append({"_k": k, "notice_id": notice, "pieces": item_id.partition("#")[2] or "0",
                         "published": q.get("published", ""), "year": q.get("year", ""), "ref": q.get("ref", ""),
                         "events": ";".join(q.get("events") or []), "listed": q.get("listed", ""),
                         **{c: x.get(c) for c in COLS if c in x},
                         "quote": redact_personal(x.get("quote") or ""),     # no ID number / address / birth date stored
                         "subject_rne_iu": rne_iu(x.get("subject_id")), "object_rne_iu": rne_iu(x.get("object_id")),
                         "flags": ";".join(x["flags"]), "model": x["_model"], "fallback": x["_fallback"],
                         "_quote": x.get("quote") or "", "_report": q.get("source") in REPORT_SOURCES})
    moved = Counter()
    if a.notices:
        moved = relocate(rows, Path(a.notices))
        dedup, by_k = [], {}
        for row in rows:                                    # a moved link already read from its own notice: once
            if row["_k"] in by_k:
                moved["duplicate_dropped"] += 1
                continue
            by_k[row["_k"]] = row
            dedup.append(row)
        rows = dedup
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "relations_all.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    notices_q = {i.split("#")[0] for i in queue}
    notices_done = {i.split("#")[0] for i in ok} - {i.split("#")[0] for i in queue if i not in ok}
    lines = [f"queue {len(queue):,} items ({len(notices_q):,} notices); done {len(ok):,} items, failed {len(recs) - len(ok):,} "
             f"(retried next session), left {len(queue) - len(recs):,}; notices complete {len(notices_done):,}",
             f"answered by the fallback: {sum(1 for r in ok.values() if r.get('fallback')):,}",
             f"items answered in several runs: {sum(len(v) > 1 for v in good.values()):,}; links added from an older run's answer "
             f"(union): {union_added[0]:,}",
             f"links kept {len(rows):,} (after checks, duplicates across pieces removed)",
             "by relation: " + str(Counter(r["relation"] for r in rows).most_common()),
             "by action: " + str(Counter(r["action"] for r in rows).most_common()),
             "notices with >= 1 link: " + f"{len({r['notice_id'] for r in rows}):,}",
             *([f"re-split: links moved to the notice their quote is in {moved['moved']:,}, then duplicates dropped "
                f"{moved['duplicate_dropped']:,}; quote not in the current notice nor its neighbours (kept) "
                f"{moved['kept_own_notice']:,}; notice id gone {moved['not_in_current_split']:,}"] if a.notices else []),
             "flags (all links, before dropping): " + str(flags.most_common())]
    if a.remaining:
        left, size = [], [0, 0]
        for q in queue.values():                 # queue order = priority order of the first queue
            if q["id"] in ok:
                continue
            k = 0 if size[0] <= size[1] else 1
            left.append({**q, "part": k})
            size[k] += len(q["text"])
        with gzip.open(a.remaining, "wt", encoding="utf-8") as fh:
            fh.writelines(json.dumps(q, ensure_ascii=False) + "\n" for q in left)
        pr = Counter(q.get("priority") for q in left)
        lines.append(f"remaining queue {a.remaining}: {len(left):,} items, priority {dict(sorted(pr.items(), key=str))}, "
                     f"characters per part {size[0]:,} / {size[1]:,}")
    (out / "import_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
