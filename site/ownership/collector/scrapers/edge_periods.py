"""Dated links: when each relationship of the graph started and ended (valid from / to).

Called by scrapers/graph_tables.py (main) after the edges are built -> <out>/graph/edge_periods.csv (one row per spell of a
relationship src -> dst of one type) and the columns valid_from / valid_to / status added to edges.csv.

Evidence used, per edge source:
  company reports (LLM)  every yearly report is a snapshot at its period end. A link of a reporter's table (consolidation
                         scope, holdings, shareholder structure, related-party agreements, board lists) seen in the 2019
                         report and missing from the 2020 and 2021 reports of the SAME reporter and topic, whose table was
                         read (that item gave links of the same kind), ended between 2019-12-31 and 2020-12-31. The LLM
                         misses links (recall ~0.65), so one absence alone only makes the spell "probably_ended"
                         (ABSENT_REPORTS = 2 closes it); a link missing once between two sightings is a gap (counted, not a
                         break). An agreement / appointment dated well before the report period gives its start.
  JORT notices (LLM)     appointed / acquired = start; renewed / holds = seen; ended = end; sold = end when the quote says
                         the whole stake ("la totalité", "toutes ses actions"). Board / auditor mandates: the term printed
                         ("pour une durée de trois ans", "exercices 2010, 2011 et 2012", "statuant sur l'exercice 2019") ->
                         expected end = the AGM after the last year (taken as 30 June); else the usual 3 years.
  issuer pages           seen at as_of; board / auditor term "2024 - 2026" -> expected end 2027-06-30.
  fund statements        every statement lists the whole portfolio: a holding missing from the fund's next statement ended
                         between the two dates (full history of cmf/fund_holdings.csv, not only the latest year-end).
  GLEIF                  relationship start; status INACTIVE = ended (date unknown).
  thresholds, insiders,  dated sightings.
  court claims
A company closed (JORT dissolution / liquidation, nodes.closure_date) ends its open spells at the closure date.

status (at the end of the data): ended (event, absences, closure, GLEIF inactive), probably_ended (one absence), current
(last evidence or expected end ≥ CURRENT_FROM), unknown (open, last seen earlier, no later document read).
"""
from __future__ import annotations

import gzip
import json
import re
from pathlib import Path

import pandas as pd

from ownership.collector.extract.evaluate import name_key

ABSENT_MAX = 3              # later reports of the same reporter / topic without the link -> ended: the smallest k with
FALSE_END = 0.10            #   miss_rate ** k <= FALSE_END (miss rate measured per topic and link kind), at most ABSENT_MAX
ABSENT_FUND = 1             # later fund statements without the holding -> ended (statements list the whole portfolio)
ABSENT_MIN = 2              # reports: never fewer (hand check 2026-11-14: one absence = ~40 % false ends, mostly tables
                            #   split over two pages of which only one was read that year)
BUSINESS = {"supplier_of", "lender_to", "guarantor_of", "related_party", "creditor_of", "business_leased_to",
            "business_sold_to"}   # one family: the same tie is "supplier" one year, "related party" the next
OWNERSHIP = {"shareholder_of", "subsidiary_of"}   # one family: "X subsidiary of P" one year, "P holds X" the next
FAMILY = {**{t: "business" for t in BUSINESS}, **{t: "ownership" for t in OWNERSHIP}}
DEFAULT_TERM_YEARS = 3      # board / auditor mandates without a printed term
CURRENT_FROM = "2025-01-01"
EARLY_START_DAYS = 45       # report link dated this much before the report period = its own start date
MANDATE_TYPES = {"board_member_of", "board_seat_for", "auditor_of", "court_officer_of"}
ACTION = re.compile(r"(?:^|; )action=([a-z]+)")
ATTR = lambda name: re.compile(r"(?:^|; )" + name + r"=([^;]*)")
NUM = {"un": 1, "une": 1, "deux": 2, "trois": 3, "quatre": 4, "cinq": 5, "six": 6}
WHOLE = re.compile(r"(?i)totalit[ée]|toutes?\s+(?:ses|leurs|les)\s+(?:actions|parts)|l['’]ensemble\s+(?:de\s+ses|des)\s+(?:actions|parts)")


def term_end(text: str, date: str) -> str:
    """Expected end of a mandate from its wording -> 'YYYY-06-30' (the AGM after the last year covered), or ''."""
    t = " ".join(str(text or "").split())
    y0 = int(date[:4]) if re.match(r"\d{4}", str(date or "")) else None
    m = re.search(r"(?i)statuer?\w*\s+sur\s+(?:les\s+)?(?:comptes|[ée]tats\s+financiers)[^.]{0,40}?exercice\s+(\d{4})", t)
    if m:
        return f"{int(m.group(1)) + 1}-06-30"
    m = re.search(r"(?i)exercices?\s+((?:\d{4}\s*(?:[-–/,]|et|à|au)?\s*){2,4})", t)
    if m:
        ys = [int(y) for y in re.findall(r"\d{4}", m.group(1))]
        if ys and (y0 is None or y0 - 2 <= max(ys) <= y0 + 7):
            return f"{max(ys) + 1}-06-30"
    m = re.search(r"(?i)(?:dur[ée]e|p[ée]riode|mandat)\s+(?:de\s+)?\(?(\d|un|une|deux|trois|quatre|cinq|six)\)?\s*(?:\(\d\)\s*)?"
                  r"(?:ans|ann[ée]es|exercices)", t) or \
        re.search(r"(?i)\bpour\s+(?:les\s+)?\(?(\d|deux|trois|quatre|cinq|six)\)?\s*(?:\(\d\)\s*)?(?:ans|ann[ée]es|exercices)\b", t)
    if m and y0:
        n = int(m.group(1)) if m.group(1).isdigit() else NUM[m.group(1).lower()]
        m2 = re.search(r"(?i)(?:commen[cç]ant|à partir de|a partir de)[^.]{0,30}?exercice\s+(\d{4})", t)
        start = int(m2.group(1)) if m2 else y0
        if 1 <= n <= 6:
            return f"{start + n}-06-30"
    m = re.fullmatch(r"\s*(\d{4})\s*[-–]\s*(\d{4})\s*", t)            # issuer page term "2024 - 2026"
    if m:
        return f"{int(m.group(2)) + 1}-06-30"
    return ""


def report_items(out: Path) -> dict:
    """Report queue item id -> (company hint, period end, topics)."""
    p = out / "llm_reports" / "report_queue.jsonl.gz"
    if not p.exists():
        return {}
    with gzip.open(p, "rt", encoding="utf-8") as fh:
        return {x["id"]: (x.get("company_hint") or "", x.get("period") or "", ",".join(x.get("topics") or []))
                for x in map(json.loads, fh)}


def _attr(attrs: pd.Series, name: str) -> pd.Series:
    return attrs.str.extract(ATTR(name), expand=False).fillna("").str.strip()


def observations(edges: pd.DataFrame, extra: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Edges -> dated points per relationship key: kind seen / start / end, expected end, context (for absences).
    Returns (points, coverage) where coverage[context] = sorted dates at which that context's table was read."""
    e = edges.copy()
    e["d"] = e.date.astype(str).str[:10]
    e = e[e.d.str.match(r"\d{4}-\d{2}-\d{2}")]
    a = e["attrs"].fillna("")
    e["action"] = a.str.extract(ACTION, expand=False).fillna("")
    pts = []
    cov: dict[str, set] = {}

    def add(df, kind, d=None, **cols):
        if len(df):
            pts.append(pd.DataFrame({"src": df.src.values, "dst": df.dst.values, "type": df.type.values,
                                     "d": (d if d is not None else df.d).values, "kind": kind, "source": df.source.values,
                                     **{k: (v.values if hasattr(v, "values") else v) for k, v in cols.items()}}))

    # company reports: snapshot at the period end, context = reporter | topic | type
    rep = e[e.source == "llm_reports/relations_all.csv"].copy()
    if len(rep):
        ra = rep["attrs"].fillna("")
        rep["period"] = _attr(ra, "period").str[:10]
        rep["reporter"], rep["topic"] = _attr(ra, "reporter"), _attr(ra, "topic")
        ok = rep.period.str.match(r"\d{4}-\d{2}-\d{2}") & (rep.reporter != "")
        rep_ok, rep_no = rep[ok].copy(), rep[~ok]
        rep_ok["ctx"] = "rep|" + rep_ok.reporter + "|" + rep_ok.topic + "|" + rep_ok.type.map(lambda t: FAMILY.get(t, t))
        for c, g in rep_ok.groupby("ctx"):
            cov[c] = set(g.period)
        early = rep_ok.action.isin(["appointed", "acquired"]) | ~rep_ok.type.isin(["shareholder_of", "subsidiary_of"] + list(MANDATE_TYPES))
        early &= pd.to_datetime(rep_ok.d, errors="coerce") < pd.to_datetime(rep_ok.period, errors="coerce") - pd.Timedelta(days=EARLY_START_DAYS)
        add(rep_ok, "seen", rep_ok.period, ctx=rep_ok.ctx, v=rep_ok.value.where(rep_ok.unit.astype(str).str.startswith("%"), ""))
        add(rep_ok[early], "start", ctx="")
        add(rep_no, "seen", ctx="")
    # JORT notices + other dated sources
    oth = e[e.source != "llm_reports/relations_all.csv"].copy()
    jort = oth.source == "llm_full/relations_all.csv"
    quote = _attr(oth["attrs"].fillna(""), "quote")
    start = jort & oth.action.isin(["appointed", "acquired"])
    end = jort & ((oth.action == "ended") | ((oth.action == "sold") & quote.str.contains(WHOLE)))
    seen = ~start & ~end & ~(jort & (oth.action == "proposed"))
    add(oth[start], "start", ctx="")
    add(oth[end], "end", ctx="")
    add(oth[seen & ~(jort & (oth.action == "sold"))], "seen", ctx="")
    # GLEIF inactive relationships: ended, date unknown
    gi = oth[(oth.source == "gleif/relationships.csv") & oth["attrs"].fillna("").str.contains("status=INACTIVE")]
    add(gi, "end_undated", ctx="")
    # expected mandate ends (JORT terms parsed by graph_tables.llm_edges -> term_end; issuer pages term "2024 - 2026")
    te = _attr(oth["attrs"].fillna(""), "term_end")
    tm = _attr(oth["attrs"].fillna(""), "term").map(lambda t: term_end(t, ""))
    te = te.where(te != "", tm)
    default = oth.type.isin(MANDATE_TYPES) & jort & oth.action.isin(["appointed", "renewed"]) & (te == "")
    te = te.where(~default, (pd.to_datetime(oth.d, errors="coerce") + pd.DateOffset(years=DEFAULT_TERM_YEARS)).dt.strftime("%Y-%m-%d"))
    sel = (te != "") & oth.type.isin(MANDATE_TYPES)
    add(oth[sel], "term", te[sel], ctx="", default=default[sel])
    # fund statements: full history (graph edges keep the latest year-end only)
    if extra:
        fo = extra.get("fund_obs")
        if fo is not None and len(fo):
            fo = fo.assign(kind="seen", source="cmf/fund_holdings.csv", ctx="fund|" + fo.src + "|" + fo.type)
            pts.append(fo[["src", "dst", "type", "d", "kind", "source", "ctx"]])
            for (fid, typ), ds in extra.get("fund_cov", {}).items():
                cov[f"fund|{fid}|{typ}"] = set(ds)
    # names as the documents write them (report / JORT LLM links), for the text check of absences
    written: dict[str, set] = {}
    llm = e[e.source.str.startswith("llm_")]
    la = llm["attrs"].fillna("")
    for col, nm in (("src", _attr(la, "src_name")), ("dst", _attr(la, "dst_name"))):
        for n, w in zip(llm[col], nm):
            if w:
                written.setdefault(n, set()).add(w)
    if extra is not None:
        extra["written"] = written
    P = pd.concat(pts, ignore_index=True) if pts else pd.DataFrame(columns=["src", "dst", "type", "d", "kind", "source", "ctx"])
    for c in ("ctx", "default", "v"):
        if c not in P:
            P[c] = ""
    P["v"] = P.v.fillna("").astype(str)
    P["ctx"] = P.ctx.fillna("")
    P["default"] = P["default"].fillna(False).astype(bool)
    return P, {k: sorted(v) for k, v in cov.items()}


EXIT = re.compile(r"cession|ced[ee]e?s?\b|sortie|deconsolid|liquid|absorb|fusion|dissou|cessation")


def spells(P: pd.DataFrame, cov: dict, closure: dict | None = None, names: dict | None = None,
           texts: dict | None = None, written: dict | None = None, report: dict | None = None) -> pd.DataFrame:
    """Dated points of each relationship -> spells (valid_from / valid_to with the kind of evidence).
    texts[(reporter|topic, period)] = folded page texts read for that context; an absence is void when the page still
    names the other company (any name the documents wrote for it, not on a line about a sale / exit). `report` receives
    the miss rates and the absences needed per context kind."""
    closure = closure or {}
    rows = []
    names = names or {}
    texts = texts or {}
    written = written or {}
    tok_memo: dict[str, list] = {}

    def toks(n):
        """Name variants of a node -> (word patterns, the name without spaces): a line names it when it has 70 % of the
        words (all of them for names of 1-2 words) or the name written without spaces ("SMART INK" / "SMARTINK")."""
        if n not in tok_memo:
            out = []
            for w in {*written.get(n, ()), str(names.get(n, "") or "")}:
                k = name_key(w)
                t = [x for x in k.split() if len(x) >= 3]
                if not t and len(k.replace(" ", "")) >= 2:
                    t = [k.replace(" ", "")]
                if t:
                    out.append(([re.compile(r"\b" + re.escape(x) + r"\b") for x in t], k.replace(" ", "")))
            tok_memo[n] = out
        return tok_memo[n]

    def names_line(pats, joined, line, flat):
        if len(joined) >= 6 and joined in flat:
            return True
        hits = sum(1 for p in pats if p.search(line))
        return hits == len(pats) if len(pats) <= 2 else (hits >= 0.7 * len(pats) and pats[0].search(line) is not None
                                                         or hits >= len(pats) - 1 and hits >= 3)

    ment_memo: dict[tuple, bool] = {}
    typ_memo: dict[tuple, str] = {}

    def mentioned(src, dst, c, d):
        if not c.startswith("rep|"):
            return False
        _, rp, rest = c.split("|", 2)
        tx = texts.get((rp + "|" + rest.rsplit("|", 1)[0], d))
        if not tx:
            return False
        others = [n for n in (src, dst) if n != rp] or [src, dst]
        if len(others) == 2 and rest.endswith("|ownership"):
            # neither side written as the reporter ("POUL", a sub-holding): the held company must still be on the page
            others = [src] if "subsidiary_of" in typ_memo.get((src, dst), "subsidiary_of") else [dst]
        k = (tuple(others), rp, rest, d)
        if k in ment_memo:
            return ment_memo[k]
        ok = True
        for n in others:
            found = False
            for pats, joined in toks(n):               # a line naming it that is not about a sale / exit from the group
                found = any(names_line(pats, joined, line, flat) and not EXIT.search(line)
                            for lines, flats in tx for line, flat in zip(lines, flats))
                if found:
                    break
            ok = ok and found
        ment_memo[k] = ok
        return ok
    from rapidfuzz import fuzz
    nk = {}

    def nkey(n):
        if n not in nk:
            nk[n] = name_key(str(names.get(n, n)).split(":", 1)[-1])
        return nk[n]

    # what each context saw at each date: (src, dst) pairs -> an absence is void when the same pair (any direction, for the
    # business family) or a spelling variant of the other side ("IMM. AVENUE" / "Immobilière Avenue") was seen that year
    seen_at: dict[tuple, list] = {}
    for c, d, s_, t_ in zip(P.ctx, P.d, P.src, P.dst):
        if c:
            seen_at.setdefault((c, d), []).append((s_, t_))

    def alias(src, dst, c, d):
        for s2, d2 in seen_at.get((c, d), ()):
            if {s2, d2} == {src, dst} and (c.endswith("|business") or c.endswith("|ownership")):
                return True
            if (s2 == src and fuzz.token_sort_ratio(nkey(d2), nkey(dst)) >= 88) or \
                    (d2 == dst and fuzz.token_sort_ratio(nkey(s2), nkey(src)) >= 88):
                return True
        return False

    srcfam = lambda s: s.split("/")[0].replace("relations_all.csv", "").replace("llm_full", "jort_llm").replace("llm_reports", "reports_llm")
    # pass 1: every read table of a link's contexts -> seen / variant (written another way) / mentioned (named on the page,
    # not extracted) / absent
    pending = []
    seen_at_k: dict[tuple, set] = {}                   # (context, date) -> links extracted there
    kept_at: dict[tuple, set] = {}                     # (context, date) -> links extracted / written another way / named
    first_in: dict[tuple, str] = {}                    # (context, link) -> first date seen in that context
    val_at: dict[tuple, float] = {}                    # (context, date, link) -> % held (report ownership rows)
    for (src, dst, typ), g in P.groupby(["src", "dst", "type"], sort=False):
        k = (src, dst, typ)
        ctxs = [c for c in g.ctx.unique() if c]
        absent, variant = [], []
        seen_any = set(g.d[g.kind.isin(["seen", "start"])])   # seen that day in another document: no absence
        typ_memo[(src, dst)] = typ
        for c in ctxs:
            gc = g[g.ctx == c]
            seen_c = set(gc.d)
            first_in[(c, k)] = min(seen_c)
            for d, v in zip(gc.d, gc.v):
                seen_at_k.setdefault((c, d), set()).add(k)
                kept_at.setdefault((c, d), set()).add(k)
                if v not in ("", None):
                    try:
                        val_at[(c, d, k)] = float(v)
                    except ValueError:
                        pass
            for d in cov.get(c, []):
                if d in seen_c or d in seen_any:
                    kept_at.setdefault((c, d), set()).add(k)
                    continue
                if alias(src, dst, c, d) or mentioned(src, dst, c, d):
                    variant.append(d)
                    kept_at.setdefault((c, d), set()).add(k)
                else:
                    absent.append((d, c))
        absent = [(d, c) for d, c in absent if d not in set(variant)]   # written another way in another document that day
        pending.append((k, g, absent, variant, ctxs))

    def comparable(c, d):
        """The page read at d is the same kind of table as the one before: it still has half of the links seen there
        (a post-AGM balance sheet filed under 'participations', names lost by the text extraction -> no evidence)."""
        dates = cov.get(c, [])
        i = dates.index(d) if d in dates else 0
        if i == 0:
            return True
        before = seen_at_k.get((c, dates[i - 1]), set())
        if len(before) < 3:
            return True
        return len(before & kept_at.get((c, d), set())) / len(before) >= 0.5

    def renamed(k, c, d):
        """A link new in this table at d, from / to the same company, with the same % and a related name: the company
        was renamed or written otherwise ("BTK Conseil - SCIF" / "Société du Conseil et de l'Intermédiation Financière")."""
        src, dst, _ = k
        vs = [(dd, v) for dd, v in val_by_key.get((c, k), []) if dd < d]
        if not vs:
            return False
        v0 = max(vs)[1]
        if v0 <= 0:
            return False
        for k2 in seen_at_k.get((c, d), ()):
            if k2 == k or first_in.get((c, k2)) != d or val_at.get((c, d, k2)) is None:
                continue
            if abs(val_at[(c, d, k2)] - v0) > 0.011 * max(1.0, v0 / 100):
                continue
            s2, d2, _ = k2
            if s2 == src and d2 != dst:
                a_, b_ = nkey(dst), nkey(d2)
            elif d2 == dst and s2 != src:
                a_, b_ = nkey(src), nkey(s2)
            else:
                continue
            if fuzz.token_set_ratio(a_, b_) >= 50 or {w for w in a_.split() if len(w) >= 4} & {w for w in b_.split() if len(w) >= 4}:
                return True
        return False

    val_by_key: dict[tuple, list] = {}
    for (c, d, k), v in val_at.items():
        val_by_key.setdefault((c, k), []).append((d, v))
    groups = []
    rates: dict[str, list] = {}
    for k, g, absent, variant, ctxs in pending:
        keep = []
        for d, c in absent:
            if not c.startswith("rep|"):
                keep.append((d, c))
            elif not comparable(c, d):
                continue                               # not evidence either way
            elif renamed(k, c, d):
                variant.append(d)
            else:
                keep.append((d, c))
        absent = keep
        # miss rate per context kind = read tables between two sightings that do not have the link
        for c in ctxs:
            seen_c = set(g.d[g.ctx == c])
            lo, hi = min(seen_c), max(seen_c)
            kind = "fund" if c.startswith("fund|") else c.split("|", 2)[-1]
            r = rates.setdefault(kind, [0, 0, 0])
            inner = [d for d in cov.get(c, []) if lo < d < hi]
            r[0] += sum(1 for d, cc in absent if cc == c and lo < d < hi)
            r[1] += len(inner)
            r[2] += sum(1 for d in set(variant) if lo < d < hi)
        groups.append((k, g, absent, variant))
    need_k = {}
    for kind, (m, n, v) in rates.items():
        miss = (m + 1) / (n + 2)
        need_k[kind] = ABSENT_FUND if kind == "fund" else next((j for j in range(ABSENT_MIN, ABSENT_MAX + 1) if miss ** j <= FALSE_END), ABSENT_MAX)
    if report is not None:
        report.update(rates=rates, need=need_k)
    for (src, dst, typ), g, absent, variant in groups:
        ev = [(r.d, r.kind, r.source, r.default) for r in g.itertuples()]
        ev += [(d, "absent", c, False) for d, c in absent]
        ev += [(d, "variant", "variant", False) for d in set(variant)]
        order = {"start": 0, "seen": 1, "variant": 1, "term": 2, "end": 3, "end_undated": 4, "absent": 5}
        ev.sort(key=lambda x: (x[0], order[x[1]]))
        sp, out = None, []
        last_absent = ""
        for d, kind, src_, dflt in ev:
            if kind == "end_undated":
                if sp:
                    sp.update(to_basis="gleif_inactive", status="ended")
                continue
            if kind == "variant":                      # keeps an open spell going, never opens one
                if sp is not None and not sp.get("closed"):
                    if sp["absent_run"]:
                        sp["gaps"] += sp["absent_run"]
                    sp.update(last_seen=max(sp["last_seen"], d), absent_run=0, first_absent="")
                    sp["n_variant"] = sp.get("n_variant", 0) + 1
                continue
            if kind in ("start", "seen"):
                if sp is None or sp.get("closed"):
                    if sp:
                        out.append(sp)
                    sp = {"first_seen": d, "last_seen": d, "valid_from": d if kind == "start" else "",
                          "from_basis": "event" if kind == "start" else "first_seen", "started_after": last_absent,
                          "n_obs": 0, "gaps": 0, "absent_run": 0, "first_absent": "", "sources": set(), "expected_end": "",
                          "term_default": False}
                if kind == "start" and not sp["valid_from"]:
                    sp.update(valid_from=d, from_basis="event")
                if sp["absent_run"]:
                    sp["gaps"] += sp["absent_run"]
                sp.update(last_seen=max(sp["last_seen"], d), absent_run=0, first_absent="")
                sp["n_obs"] += 1
                sp["sources"].add(srcfam(src_))
            elif kind == "term":
                if sp is None or sp.get("closed"):
                    continue
                if d > sp["expected_end"]:
                    sp.update(expected_end=d, term_default=bool(dflt))
            elif kind == "end":
                if sp is None or sp.get("closed"):
                    sp = {"first_seen": d, "last_seen": d, "valid_from": "", "from_basis": "", "started_after": "", "n_obs": 1,
                          "gaps": 0, "absent_run": 0, "first_absent": "", "sources": {srcfam(src_)}, "expected_end": "",
                          "term_default": False}
                sp.update(valid_to=d, to_basis="event", status="ended", closed=True)
                sp["sources"].add(srcfam(src_))
            elif kind == "absent":
                last_absent = d
                if sp is None or sp.get("closed"):
                    continue
                sp["absent_run"] += 1
                if not sp["first_absent"]:
                    sp["first_absent"] = d
                need = ABSENT_FUND if src_.startswith("fund|") else need_k.get(src_.split("|", 2)[-1], ABSENT_MAX)
                if sp["absent_run"] >= need:
                    sp.update(valid_to="", ended_after=sp["last_seen"], ended_by=sp["first_absent"], to_basis="absent",
                              status="ended", closed=True, n_absent=sp["absent_run"])
        if sp:
            out.append(sp)
        for sp in out:
            if not sp.get("closed"):
                if sp["absent_run"]:                   # fewer absences than needed: still open, the count is kept
                    sp["n_absent"] = sp["absent_run"]
                if sp.get("status") != "ended":
                    sp["status"] = ""
            cl = min((closure.get(n, "") for n in (src, dst) if closure.get(n, "")), default="")
            if cl and sp.get("status") not in ("ended",) and cl >= (sp["valid_from"] or sp["first_seen"]):
                sp.update(valid_to=cl, to_basis="company_closed", status="ended")
            if not sp.get("status"):
                if sp["expected_end"] and not sp.get("valid_to"):
                    sp.update(valid_to=sp["expected_end"], to_basis="term_default" if sp["term_default"] else "term")
                last = max(sp["last_seen"], sp.get("valid_to") or "")
                sp["status"] = "current" if last >= CURRENT_FROM else "unknown"
            rows.append({"src": src, "dst": dst, "type": typ, "spell": len(rows), **{k: v for k, v in sp.items()
                         if k not in ("closed", "absent_run", "first_absent", "term_default")},
                         "sources": ",".join(sorted(sp["sources"]))})
    rows = merge_gaps(rows)
    d = pd.DataFrame(rows)
    if len(d):
        d["spell"] = d.groupby(["src", "dst", "type"]).cumcount()
        for c in ("valid_to", "to_basis", "ended_after", "ended_by", "n_absent", "n_variant"):
            if c not in d:
                d[c] = ""
        d = d.fillna("")
        d["n_absent"] = d.n_absent.map(lambda v: int(v) if v != "" else "")
        # one date for timelines: start = valid_from, else first_seen; end = valid_to, else ended_by, else open
        d["from"] = d.valid_from.where(d.valid_from != "", d.first_seen)
        d["to"] = d.valid_to.where(d.valid_to != "", d.ended_by)
        d = d[["src", "dst", "type", "spell", "from", "to", "status", "first_seen", "last_seen", "n_obs", "gaps", "valid_from",
               "from_basis", "started_after", "valid_to", "to_basis", "ended_after", "ended_by", "n_absent", "expected_end",
               "n_variant", "sources"]]
    return d


MERGE_YEARS = 5           # a link of the reports that ended on absences and comes back within this many years = one spell


def merge_gaps(rows: list[dict]) -> list[dict]:
    """Report links that 'end' on absences and are seen again a few years later: a reading gap (tables split over pages,
    pages not selected that year) is far likelier than an exit and a return -> one spell, the missing years as gaps."""
    out: list[dict] = []
    for r in rows:
        p = out[-1] if out else None
        if (p and (p["src"], p["dst"], p["type"]) == (r["src"], r["dst"], r["type"]) and p.get("to_basis") == "absent"
                and "reports_llm" in p["sources"] and r["first_seen"][:4].isdigit() and p["last_seen"][:4].isdigit()
                and int(r["first_seen"][:4]) - int(p["last_seen"][:4]) <= MERGE_YEARS):
            m = dict(r)
            m.update(first_seen=p["first_seen"], valid_from=p["valid_from"], from_basis=p["from_basis"],
                     started_after=p["started_after"], n_obs=p["n_obs"] + r["n_obs"],
                     gaps=p["gaps"] + r["gaps"] + int(p.get("n_absent") or 0),
                     n_variant=(p.get("n_variant") or 0) + (r.get("n_variant") or 0),
                     sources=",".join(sorted(set(p["sources"].split(",")) | set(r["sources"].split(",")))))
            out[-1] = m
        else:
            out.append(r)
    return out


def miss_rates(P: pd.DataFrame, cov: dict) -> dict:
    """Share of read tables between two sightings of a link that do not have it, per context kind: reports
    'topic|kind' (LLM recall + names written otherwise), funds 'fund' (mostly real trading: a fund sells and buys back)."""
    res: dict[str, list] = {}
    for (c, s, d), g in P[P.ctx != ""].groupby(["ctx", "src", "dst"]):
        ds = sorted(set(g.d))
        if len(ds) < 2:
            continue
        k = "fund" if c.startswith("fund|") else c.split("|", 2)[-1]          # topic|kind
        inner = [x for x in cov.get(c, []) if ds[0] < x < ds[-1]]
        r = res.setdefault(k, [0, 0])
        r[0] += sum(x not in ds for x in inner)
        r[1] += len(inner)
    return res


def absences_needed(rates: dict) -> dict:
    """Context kind -> absences in a row that end a spell: smallest k with miss ** k <= FALSE_END (1..ABSENT_MAX)."""
    out = {}
    for k, (m, n) in rates.items():
        if k == "fund":
            continue
        miss = (m + 1) / (n + 2)
        out[k] = next((j for j in range(1, ABSENT_MAX + 1) if miss ** j <= FALSE_END), ABSENT_MAX)
    return out


def active_at(periods: pd.DataFrame, date: str, grace_years: int = 1) -> pd.DataFrame:
    """Spells in force at `date` (for the contagion engine): started (from) on or before it, not ended before it; an open
    spell counts until last_seen + grace_years (a link seen once in 2012 says nothing about 2024)."""
    p = periods
    start = p["from"].replace("", "0000")
    end = p["to"].where(p["to"] != "", (pd.to_datetime(p.last_seen, errors="coerce") + pd.DateOffset(years=grace_years))
                        .dt.strftime("%Y-%m-%d").fillna("9999"))
    end = end.where(~((p["to"] == "") & (p.status == "current")), "9999")
    return p[(start <= date) & (end >= date)]


def report_texts(out: Path, edges: pd.DataFrame) -> dict:
    """(reporter node | topic, period end) -> folded lines (and pairs of lines) of each report item read for it."""
    from ownership.collector.extract.evaluate import fold
    p = out / "llm_reports" / "report_queue.jsonl.gz"
    rep = edges[edges.source == "llm_reports/relations_all.csv"]
    if not p.exists() or not len(rep):
        return {}
    rp = _attr(rep["attrs"].fillna(""), "reporter")
    with gzip.open(p, "rt", encoding="utf-8") as fh:
        q = [json.loads(x) for x in fh]
    doc_hint = {x["doc"]: x.get("company_hint") or "" for x in q}
    hint_rep: dict[str, set] = {}
    for r, ev in set(zip(rp, rep.evidence)):
        if r:
            hint_rep.setdefault(doc_hint.get(ev, ""), set()).add(r)
    out_: dict[tuple, list] = {}
    for x in q:
        per = (x.get("period") or "")[:10]
        if not re.match(r"\d{4}-\d{2}-\d{2}", per):
            continue
        topic = "+".join(x.get("topics") or [])
        lines = [fold(l) for l in (x.get("text") or "").splitlines() if l.strip()]   # fold() joins lines: one by one
        lines = lines + [a + " " + b for a, b in zip(lines, lines[1:])]                 # + wrapped table rows
        t = (lines, [re.sub(r"[^a-z0-9]+", "", x) for x in lines])                      # + without spaces / marks
        for r in hint_rep.get(x.get("company_hint") or "", ()):
            out_.setdefault((r + "|" + topic, per), []).append(t)
    return out_


def build_periods(edges: pd.DataFrame, nodes: pd.DataFrame, extra: dict | None = None,
                  out: Path | None = None) -> tuple[pd.DataFrame, list[str]]:
    P, cov = observations(edges, extra)
    closure = {}
    if "closure_date" in nodes:
        c = nodes[nodes.closure_date.fillna("").astype(str).str.match(r"\d{4}-\d{2}-\d{2}")]
        closure = dict(zip(c.node_id, c.closure_date.astype(str).str[:10]))
    names = nodes.set_index("node_id").name.to_dict() if len(nodes) else {}
    texts = report_texts(out, edges) if out is not None else {}
    rep: dict = {}
    per = spells(P, cov, closure, names, texts, (extra or {}).get("written", {}), rep)
    lines = [f"edge_periods.csv: {len(per)} spells of {per[['src', 'dst', 'type']].drop_duplicates().shape[0]} relationships",
             "  read tables between two sightings: link absent / written another way or named on the page -> absences "
             "that end a spell:"]
    for fam, (m, n, v) in sorted(rep["rates"].items(), key=lambda x: -x[1][1]):
        if n >= 30:
            lines.append(f"    {fam:36} absent {m:6} / {n:6} = {m / n:5.1%}, variant {v:5}  -> {rep['need'].get(fam)}")
    lines.append("  status: " + str(per.status.value_counts().to_dict()))
    lines.append("  end evidence: " + str(per.to_basis.value_counts().to_dict()))
    lines.append("  start evidence: " + str(per.from_basis.value_counts().to_dict()))
    multi = per.groupby(["src", "dst", "type"]).size()
    lines.append(f"  relationships with 2+ spells: {(multi > 1).sum()}; seen in 2+ years: "
                 f"{(per.first_seen.str[:4] != per.last_seen.str[:4]).sum()}")
    return per, lines


def annotate(edges: pd.DataFrame, per: pd.DataFrame) -> pd.DataFrame:
    """edges.csv + valid_from / valid_to / status of the spell each edge belongs to (by its date)."""
    if not len(per):
        return edges.assign(valid_from="", valid_to="", status="")
    e = edges.reset_index(drop=True).copy()
    e["_i"] = range(len(e))
    e["_d"] = e.date.astype(str).str[:10]
    m = e[["_i", "src", "dst", "type", "_d"]].merge(per[["src", "dst", "type", "from", "to", "status", "first_seen", "last_seen"]],
                                                   on=["src", "dst", "type"])
    # the spell whose span holds the edge date, else the nearest one before it
    m["hit"] = (m["_d"] >= m.first_seen) & ((m["_d"] <= m.last_seen) | (m["to"] == "") | (m["_d"] <= m["to"]))
    m = m.sort_values(["_i", "hit", "first_seen"], ascending=[True, False, False]).drop_duplicates("_i")
    m = m.set_index("_i")
    e["valid_from"] = e._i.map(m["from"]).fillna("")
    e["valid_to"] = e._i.map(m["to"]).fillna("")
    e["status"] = e._i.map(m["status"]).fillna("")
    return e.drop(columns=["_i", "_d"])
