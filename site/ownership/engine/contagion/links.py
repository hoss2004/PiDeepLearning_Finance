"""Links in force on a date between listed companies (dated graph: graph/edge_periods.csv).

direct   a spell src -> dst between two listed shares (holding, subsidiary, board member / seat, loan, supply, guarantee,
         agreement, claim...), in force on the date;
shared   one intermediary tied to both on the date: a shareholder, a board member, a board-seat holder, a small audit firm
         (as in graph_tables.listed_pairs: intermediaries tied to 2..15 listed companies, audit networks and auditors of more
         than 4 listed companies left out);
past     the same pair was linked (directly or through one intermediary) only BEFORE the date (ended), future = only after:
         placebo groups for the event study (a link that does not exist yet cannot carry a shock).
A spell is in force from `from` (else first_seen) to `to`; an open spell until a year after last_seen, or with no end when
its status is current (scrapers/edge_periods.active_at)."""
from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

SHARED_TYPES = {"shareholder_of", "board_member_of", "board_seat_for", "auditor_of"}
SKIP_DIRECT = {"market_service_for", "court_officer_of", "creditor_in_court", "fund_lends_to", "fund_holds", "insider_of",
               "acts_in_concert_with", "threshold_crossing"}
BIZ = {"supplier_of", "lender_to", "guarantor_of", "related_party", "creditor_of", "business_leased_to", "business_sold_to"}
OWN = {"shareholder_of", "subsidiary_of", "absorbed_by"}
BOARD = {"board_member_of", "board_seat_for"}
SHARED_MAX, AUDITOR_MAX = 15, 4


def family(typ: str) -> str:
    return "ownership" if typ in OWN else "board" if typ in BOARD else "business" if typ in BIZ else typ


class Links:
    def __init__(self, out: Path, listed: set[str]):
        g = out / "graph"
        p = pd.read_csv(g / "edge_periods.csv", dtype=str, keep_default_na=False)
        start = p["from"].where(p["from"] != "", p.first_seen).replace("", "0000-00-00")
        open_end = (pd.to_datetime(p.last_seen, errors="coerce") + pd.DateOffset(years=1)).dt.strftime("%Y-%m-%d").fillna("9999-12-31")
        end = p["to"].where(p["to"] != "", open_end.where(p.status != "current", "9999-12-31"))
        p = p.assign(start=start, end=end)
        self.listed = listed
        # audit networks / big auditors never make a shared pair
        from ownership.collector.scrapers.graph_tables import AUDIT_NETWORK, org_key
        from ownership.collector.scrapers.bvmt_pricehist import key
        networks = {"ORG:" + org_key(key(n)) for _, n in AUDIT_NETWORK}
        d = p[p.src.isin(listed) & p.dst.isin(listed) & ~p.type.isin(SKIP_DIRECT)].copy()
        # ownership strength: a subsidiary, or a stake of 20 % or more somewhere in the evidence = major; else a portfolio line
        e = pd.read_csv(g / "edges.csv", dtype=str, keep_default_na=False, usecols=["src", "dst", "type", "value", "unit"])
        e = e[e.type.isin(["shareholder_of"]) & e.unit.str.startswith("%")]
        pct = e.assign(v=pd.to_numeric(e.value, errors="coerce")).groupby(["src", "dst"]).v.max()
        d["major"] = [t in ("subsidiary_of", "absorbed_by") or (t == "shareholder_of" and pct.get((a, b), 0) >= 20)
                      for a, b, t in zip(d.src, d.dst, d.type)]
        self.direct = d[["src", "dst", "type", "start", "end", "major"]].reset_index(drop=True)
        s = p[p.type.isin(SHARED_TYPES) & p.dst.isin(listed) & ~p.src.isin(listed | networks)]
        self.shared = s[["src", "dst", "type", "start", "end"]].reset_index(drop=True)
        self._d = {c: self.direct[c].to_numpy(dtype=str) for c in ("src", "dst", "type", "start", "end")}
        self._d["major"] = self.direct.major.to_numpy(dtype=bool)
        self._s = {c: self.shared[c].to_numpy(dtype=str) for c in ("src", "dst", "type", "start", "end")}
        # per listed company: indices of its direct spells and of the shared spells of its intermediaries
        self.d_by = defaultdict(list)
        for i, (a, b) in enumerate(zip(self._d["src"], self._d["dst"])):
            self.d_by[a].append(i)
            self.d_by[b].append(i)
        self.s_by_dst = defaultdict(list)
        self.s_by_src = defaultdict(list)
        for i, (a, b) in enumerate(zip(self._s["src"], self._s["dst"])):
            self.s_by_dst[b].append(i)
            self.s_by_src[a].append(i)

    def of(self, a: str, date: str) -> dict[str, dict]:
        """Listed companies linked to `a`: {b: {"now": set of kinds, "past": set, "future": set}} for the date."""
        out: dict[str, dict] = defaultdict(lambda: {"now": set(), "past": set(), "future": set()})
        D = self._d
        for i in self.d_by.get(a, ()):
            b = D["dst"][i] if D["src"][i] == a else D["src"][i]
            f = family(D["type"][i])
            kind = "direct_" + f + (("_major" if D["major"][i] else "_minor") if f == "ownership" else "")
            when = "now" if D["start"][i] <= date <= D["end"][i] else "past" if D["end"][i] < date else "future"
            out[b][when].add(kind)
        S = self._s
        for i in self.s_by_dst.get(a, ()):
            via, ta = S["src"][i], S["type"][i]
            # intermediaries tied to too many listed companies at that date say nothing about a pair
            n_now = len({S["dst"][j] for j in self.s_by_src[via] if S["type"][j] == ta and S["start"][j] <= date <= S["end"][j]})
            if n_now > (AUDITOR_MAX if ta == "auditor_of" else SHARED_MAX):
                continue
            kind = "shared_" + ("board" if ta in BOARD else "shareholder" if ta == "shareholder_of" else "auditor")
            for j in self.s_by_src[via]:
                if S["dst"][j] == a or S["type"][j] != ta:
                    continue
                lo, hi = max(S["start"][i], S["start"][j]), min(S["end"][i], S["end"][j])
                if lo > hi:
                    continue                           # both tied, but never at the same time: no pair
                when = "now" if lo <= date <= hi else "past" if hi < date else "future"
                out[S["dst"][j]][when].add(kind)
        return dict(out)
