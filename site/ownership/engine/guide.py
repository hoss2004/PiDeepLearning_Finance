"""Company guide helpers used by the pages and the assistant: plain labels of the link records and their sources,
business groups (control_groups), the next official publication (next_publication), forecasts for every listed company.
The static guide itself (local HTML, person names: never published) is written by guide/build.py in the development
folder."""
from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

TYPES = ["shareholder_of", "subsidiary_of", "threshold_crossing", "fund_holds", "fund_lends_to", "acts_in_concert_with",
         "board_member_of", "board_seat_for", "insider_of", "auditor_of", "court_officer_of", "creditor_in_court",
         "lender_to", "guarantor_of", "supplier_of", "creditor_of", "related_party", "business_leased_to",
         "business_sold_to", "absorbed_by", "market_service_for"]
SOURCES = {   # edges.csv source -> (short label, what it is, how it was read)
    "issuer_snapshots/shareholders.csv": ("Exchange company page", "the company's page on the stock exchange site", "copied as published"),
    "issuer_snapshots/board.csv": ("Exchange company page", "the company's page on the stock exchange site", "copied as published"),
    "issuer_snapshots/auditors.csv": ("Exchange company page", "the company's page on the stock exchange site", "copied as published"),
    "threshold_declarations.csv": ("Threshold declaration", "a legal declaration of crossing an ownership threshold (5 %, 10 %, …)", "read by rules"),
    "threshold_concert.csv": ("Threshold declaration", "the 'acting in concert' table of a threshold declaration", "read by rules"),
    "insider_declarations.csv": ("Insider declaration", "a declaration of trades by an insider of a listed company", "read by rules"),
    "cmf/fund_holdings.csv": ("Fund portfolio", "an investment fund's portfolio published in the market regulator's (CMF) bulletin", "read by rules"),
    "jort/notice_matches.csv": ("Court notice", "a court notice in the Official Gazette (JORT) naming both companies", "matched by name only"),
    "gleif/relationships.csv": ("GLEIF register", "the international legal-entity register (LEI)", "copied as published"),
    "llm_full/relations_all.csv": ("Official Gazette notice", "a legal notice in the Official Gazette (JORT)", "read by AI, quote checked"),
    "llm_reports/relations_all.csv": ("Annual report", "a company's financial statements or annual report", "read by AI, quote checked"),
}
CONTROL_ROLE_NO = re.compile(r"[ée]quivalence|\bm\W?e\b|\bmee\b|associ[ée]e|proportionnelle", re.I)
EXTRA_KEYS = ("shares", "quantity", "member", "link", "function", "operation", "thresholds", "counterparty", "term",
              "represented_by", "target")
KINDS_USED = {"direct_ownership_control": "control (50 % or more, or a subsidiary)",
              "direct_ownership_20_50": "a stake of 20 to 50 %",
              "shared_board_up": "a shared board member (seen on rises only)"}


def attrs_of(s: str) -> dict:
    """'a=1; quote=x; y' -> dict (a quote may itself hold '; ': everything up to the next 'key=' belongs to it)."""
    out, key = {}, None
    for part in re.split(r"; (?=\w+=)", s or ""):
        if "=" in part:
            key, v = part.split("=", 1)
            out[key] = v
        elif key:
            out[key] += "; " + part
    return out


def evidence(src: str, ev: str, root: Path) -> tuple[str, str]:
    """Plain label + link (web URL or a local file next to the guide) of one record's document."""
    ev = ev or ""
    if ev.startswith("http"):
        return ev.rsplit("/", 1)[-1].removesuffix(".pdf").replace("-", " "), ev
    if ev.startswith("test4/"):
        p = root / ev.removeprefix("test4/")
        return ev.rsplit("/", 1)[-1].removesuffix(".pdf").replace("-", " "), ("../" + ev.removeprefix("test4/")) if p.exists() else ""
    if ev.startswith("BVMT:"):
        f = ev.split("/")[-1].replace("-", " ")
        return f"exchange filing: {f}", ""
    if ev.startswith("CMF:"):
        m = re.match(r"(?i)CMF:(.+?)_(ef[cdi])_?(\d\d)\.?(\d\d)\.?(\d\d(?:\d\d)?)(?:_\d)?$", ev) or re.match(r"(?i)CMF:(.+?)_(ef[cdi])_?()()(\d{4})$", ev)
        if m:
            kind = {"efc": "consolidated statements", "efd": "annual statements", "efi": "interim statements"}[m.group(2).lower()]
            y = m.group(5) if len(m.group(5)) == 4 else "20" + m.group(5)
            when = f"at {y}-{m.group(4)}-{m.group(3)}" if m.group(3) else "for " + y      # Python 3.11 : pas de f-string imbriquée
            return f"{kind} of {m.group(1).replace('_', ' ').upper()} {when} (filed with the CMF)", ""
        return "statements filed with the CMF: " + ev[4:], ""
    m = re.match(r"(\d{4})-(\d{3})-\w+-(\S+)", ev)
    if m:
        return f"JORT issue {m.group(1)}-{m.group(2)}, notice {m.group(3)}", ""
    if re.match(r"(?i)bo\d{6}", ev):
        return f"CMF bulletin {ev}", ""
    return ev, ""


def extra_text(t: str, a: dict) -> str:
    bits = []
    if a.get("shares"):
        try:
            bits.append(f"{float(a['shares']):,.0f} shares".replace(",", " "))
        except ValueError:
            pass
    if a.get("quantity") and t == "fund_holds":
        try:
            bits.append(f"{float(a['quantity']):,.0f} shares".replace(",", " "))
        except ValueError:
            pass
    for k, label in (("member", "seat held by"), ("represented_by", "represented by"), ("link", "link"),
                     ("function", "function"), ("operation", "operation"), ("thresholds", "thresholds"),
                     ("counterparty", "other party"), ("term", "term")):
        if a.get(k):
            bits.append(f"{label}: {a[k]}")
    return "; ".join(bits)


def num(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return int(f) if f.is_integer() else round(f, 4)


def control_groups(edges: pd.DataFrame, kind: dict, today: str) -> list[dict]:
    """Business groups = trees of control links in force, or of unknown end but seen in the last 5 years (child -> its
    strongest controlling parent). Control = holds > 50 % of the capital, or a subsidiary in a consolidation scope (not
    equity-method associates). Funds are never parents (a portfolio is not a group)."""
    cand = defaultdict(list)      # child -> [(pct or None, date, parent, from the exchange's company page)]
    recent = str(int(today[:4]) - 5) + today[4:]
    live = edges[(edges.status != "ended") & (edges.date >= recent)]
    for r in live[live.type == "shareholder_of"].itertuples(index=False):
        v = num(r.value)
        if v is not None and 50 < v <= 100 and r.unit.startswith("% capital"):
            cand[r.dst].append((v, r.date, r.src, r.source.startswith("issuer_snapshots")))
    for r in live[live.type == "subsidiary_of"].itertuples(index=False):
        a = attrs_of(r.attrs)
        if CONTROL_ROLE_NO.search(a.get("role", "")):
            continue
        v = num(r.value)
        v = v if v is not None and 0 < v <= 100 else None
        if v is not None and v < 50 and not re.search(r"glob|exclusif|\big\b|filiale", a.get("role", ""), re.I):
            continue
        cand[r.src].append((v, r.date, r.dst, False))
    # every (child, parent) with its strength: the exchange's own page first, then the number of documents, then the %
    links = []
    for child, c in cand.items():
        per = defaultdict(list)
        for v, d, p, page in c:
            if p != child and kind.get(p) != "fund":
                per[p].append((v, d, page))
        for p, l in per.items():
            pct = max((x for x, _, _ in l if x is not None), default=50.01)
            links.append(((any(pg for _, _, pg in l), len({d for _, d, _ in l}), pct), child, p))
    parent = {}
    for (page, n, pct), child, p in sorted(links, reverse=True):   # strongest first; a link closing a loop is skipped
        if child in parent:
            continue
        x, seen = p, set()
        while x in parent and x not in seen:
            seen.add(x)
            x = parent[x][0]
        if x == child or child in seen:
            continue
        parent[child] = (p, pct)
    kids = defaultdict(list)
    for c, (p, pct) in parent.items():
        kids[p].append((c, pct))
    roots = [p for p in kids if p not in parent]
    groups = []
    for r in roots:
        members, stack = [], [(r, 0, None)]
        while stack:
            x, depth, pct = stack.pop()
            members.append([x, depth, pct])
            for c, cp in sorted(kids.get(x, []), key=lambda t: (kind.get(t[0]) != "listed", -(t[1] or 0)), reverse=True):
                stack.append((c, depth + 1, None if cp == 50.01 else cp))
        n_listed = sum(kind.get(m[0]) == "listed" for m in members)
        if len(members) >= 3 or n_listed:
            groups.append({"root": r, "members": members, "n": len(members), "listed": n_listed})
    groups.sort(key=lambda g: (-g["listed"], -g["n"]))
    return groups


def next_publication(dc: pd.DataFrame, sid: str, date: str) -> str:
    d = dc[(dc.security_id == sid) & (dc.best_published != "")]
    nxt = sorted(p for p in d.best_published if p > date)
    if nxt:
        return nxt[0]
    # expected: each kind of publication (type + month of the period it covers) comes back every year about the same
    # day; its last date pushed forward by whole years. Not only the last 12 months: the exchange's listing misses a
    # whole round sometimes (no fourth-quarter figures listed in January 2026), which sent the estimate to April.
    d0, cyc = pd.Timestamp(date), []
    for _, g in d.groupby([d.doc_type, d.period_end.str[5:7]]):
        k = pd.Timestamp(g.best_published.max())
        if k < d0 - pd.DateOffset(years=3):              # no longer published
            continue
        while k <= d0:
            k += pd.DateOffset(years=1)
        cyc.append(k)
    return min(cyc).strftime("%Y-%m-%d") + " (expected)" if cyc else ""


def forecasts(out: Path, listed: list[str], date: str) -> dict:
    from ownership.engine.contagion.engine import predict
    res = {}
    for sid in listed:
        one = {}
        for name, shock in (("down", -0.10), ("up", 0.10)):
            try:
                d = predict(out, sid, date, shock)
            except (SystemExit, ValueError):
                d = pd.DataFrame()
            rows, other = [], []
            for r in d.to_dict("records"):
                if r.get("used_kind"):
                    rows.append([r["id"], KINDS_USED.get(r["used_kind"], r["used_kind"]), round(r["expected_move_d0_5"], 4),
                                 round(min(r["low"], r["high"]), 4), round(max(r["low"], r["high"]), 4),
                                 r.get("next_publication", "")])
                else:
                    other.append(r["id"])
            one[name] = {"rows": rows, "other": other}
        res[sid] = one
    return res
