"""The data behind the tools: graph (nodes, edges with their dated periods), listed pairs, groups, funds, prices, shocks,
dividends, publications, JORT events. Every function returns plain JSON-able dicts, with an `evidence` list per row
(doc label, date, quote) registered under a short reference ("E12") so an answer can cite it and the session can be
turned into a report later.

Loaded lazily from <out>/ (test4): nothing is computed at question time beyond filtering.
"""
from __future__ import annotations

import gzip
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

import pandas as pd

from ownership.engine.guide import attrs_of, control_groups, evidence, num

TODAY = pd.Timestamp.now().strftime("%Y-%m-%d")

# (type, side of the company we look at) per section; "src" = the company is the edge source
SECTIONS = {
    "owners":   [("shareholder_of", "dst"), ("subsidiary_of", "src"), ("threshold_crossing", "dst"),
                 ("absorbed_by", "src"), ("acts_in_concert_with", "both")],
    "holdings": [("shareholder_of", "src"), ("subsidiary_of", "dst"), ("threshold_crossing", "src"),
                 ("absorbed_by", "dst"), ("fund_holds", "src")],
    "funds":    [("fund_holds", "dst")],
    "board":    [("board_member_of", "dst"), ("board_seat_for", "dst"), ("insider_of", "dst")],
    "roles":    [("board_member_of", "src"), ("board_seat_for", "src"), ("insider_of", "src")],
    "money":    [("lender_to", "both"), ("guarantor_of", "both"), ("creditor_of", "both"), ("fund_lends_to", "both")],
    "business": [("supplier_of", "both"), ("related_party", "both"), ("business_leased_to", "both"),
                 ("business_sold_to", "both"), ("market_service_for", "both")],
    "auditors": [("auditor_of", "dst")],
    "clients":  [("auditor_of", "src")],
    "court":    [("court_officer_of", "both"), ("creditor_in_court", "both")],
}
# how to say "src <verb> dst"
VERB = {"shareholder_of": "owns shares in", "subsidiary_of": "is a subsidiary of", "threshold_crossing":
        "crossed an ownership threshold in", "absorbed_by": "was merged into", "acts_in_concert_with": "acts in concert with",
        "fund_holds": "(investment fund) holds shares of", "fund_lends_to": "(investment fund) holds bonds of",
        "board_member_of": "sits on the board / management of", "board_seat_for": "holds a board seat (through a representative) in",
        "insider_of": "is a declared insider of", "auditor_of": "audits", "court_officer_of": "is the court-appointed officer of",
        "creditor_in_court": "claims money in court from", "lender_to": "lends to", "guarantor_of": "guarantees the debts of",
        "creditor_of": "is owed money by", "supplier_of": "supplies", "related_party": "has related-party dealings with",
        "business_leased_to": "leased a business to", "business_sold_to": "sold a business to",
        "market_service_for": "provides market services (broker, depository, rating) to"}
SOURCE_LABEL = {
    "issuer_snapshots/shareholders.csv": "exchange company page", "issuer_snapshots/board.csv": "exchange company page",
    "issuer_snapshots/auditors.csv": "exchange company page", "threshold_declarations.csv": "threshold declaration",
    "threshold_concert.csv": "threshold declaration", "insider_declarations.csv": "insider declaration",
    "cmf/fund_holdings.csv": "fund portfolio (CMF bulletin)", "jort/notice_matches.csv": "court notice (JORT, name match)",
    "gleif/relationships.csv": "GLEIF register", "llm_full/relations_all.csv": "Official Gazette (JORT) notice, read by AI",
    "llm_reports/relations_all.csv": "annual report / financial statements, read by AI"}
PATH_SKIP = {"auditor_of", "creditor_in_court", "market_service_for", "court_officer_of", "fund_lends_to"}
KIND_RANK = {"listed": 0, "state": 1, "company": 2, "issuer": 2, "delisted": 3, "fund": 4, "person": 5}


class shared_cache:
    """Like functools.cached_property, but the value is kept in the instance's `_cache` dict, which forks of a Store share:
    what one request computes (name index, groups, prices ...) is computed once per process, not once per request."""

    def __init__(self, f):
        self.f, self.name, self.__doc__ = f, f.__name__, f.__doc__

    def __set_name__(self, owner, name):
        self.name = name

    def __get__(self, obj, cls=None):
        if obj is None:
            return self
        c = obj.__dict__.setdefault("_cache", {})
        if self.name not in c:
            c[self.name] = self.f(obj)
        return c[self.name]


def fold(s) -> str:
    s = unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode().lower()
    return " ".join(re.sub(r"[^a-z0-9]+", " ", s).split())


def in_force(e: dict, date: str | None) -> bool:
    """Was this record's tie in force on `date`? None = now (anything not ended)."""
    if date is None:
        return e["status"] != "ended"
    start = e["valid_from"] or e["date"] or "0000"
    if start > date:
        return False
    if e["valid_to"]:
        return e["valid_to"] >= date
    if e["status"] == "current":
        return True
    seen = e["date"] or start                         # open spell: counts until a year after it was last seen
    return f"{int(seen[:4]) + 1}{seen[4:]}" >= date


class Store:
    def __init__(self, out: str | Path = "test4"):
        self.out = Path(out)
        self._cache: dict = {}                         # loaded tables and indexes (shared with forks)
        self.refs: dict[str, dict] = {}               # "E12" -> evidence item (filled as tools are called)
        self._ref_of: dict[tuple, str] = {}

    # ---- loading --------------------------------------------------------------------------------------------------
    @shared_cache
    def nodes(self) -> dict:
        n = pd.read_csv(self.out / "graph" / "nodes.csv", dtype=str, keep_default_na=False, low_memory=False)
        d = {r["node_id"]: r for r in n.to_dict("records")}
        for r in d.values():
            if r.get("kind") == "person":
                r["name"] = re.sub(r"^(?:(?:mr|mrs|ms|mme|mlle|melle|monsieur|madame|dr|m)\b\.?\s*)+", "", r["name"],
                                   flags=re.I).strip() or r["name"]
        return d

    @shared_cache
    def edges(self) -> list[dict]:
        e = pd.read_csv(self.out / "graph" / "edges.csv", dtype=str, keep_default_na=False, low_memory=False)
        rows = e.to_dict("records")
        for r in rows:
            r["a"] = attrs_of(r.pop("attrs"))
        return rows

    @shared_cache
    def by_node(self) -> dict:
        idx = defaultdict(list)
        for i, e in enumerate(self.edges):
            idx[e["src"]].append(i)
            if e["dst"] != e["src"]:
                idx[e["dst"]].append(i)
        return idx

    @shared_cache
    def kind(self) -> dict:
        k = {i: r.get("kind", "") for i, r in self.nodes.items()}
        for e in self.edges:
            for x in (e["src"], e["dst"]):
                k.setdefault(x, x.split(":", 1)[0].lower())
        return k

    def fork(self) -> "Store":
        """Same loaded data, own references (E1, D1 ...): one per conversation in a long-running process (web app)."""
        import copy
        f = copy.copy(self)                             # shallow: the same _cache dict, nothing reloaded
        f.refs, f._ref_of = {}, {}
        return f

    def name(self, i: str) -> str:
        r = self.nodes.get(i)
        return r["name"] if r else i.split(":", 1)[-1]

    @shared_cache
    def data_date(self) -> str:
        """Date of the data: last price day and the day the graph was built."""
        g = pd.Timestamp((self.out / "graph" / "edges.csv").stat().st_mtime, unit="s").strftime("%Y-%m-%d")
        return g

    # ---- names ----------------------------------------------------------------------------------------------------
    @shared_cache
    def _names(self) -> tuple[list[str], list[str]]:
        """Folded name variants -> node id (node name, ticker, registry name, names merged into it)."""
        keys, ids = [], []

        def add(k, i):
            k = fold(k)
            if k:
                keys.append(k)
                ids.append(i)
        for i, r in self.nodes.items():
            add(r.get("name"), i)
            add(r.get("ticker"), i)
            add(r.get("rne_name"), i)
        for i, al in self.aliases.items():               # the exchange's own names of each listed company
            if i in self.nodes:
                for a in al:
                    add(a, i)
        p = self.out / "graph" / "merged_nodes.csv"
        if p.exists():
            for r in pd.read_csv(p, dtype=str, keep_default_na=False).to_dict("records"):
                if r["to_id"] in self.nodes:
                    add(r["from_name"], r["to_id"])
        return keys, ids

    @shared_cache
    def aliases(self) -> dict:
        """Listed company -> every name the exchange printed for it (ownership.collector.scrapers.bvmt_link); cached in <out>/ask/aliases.json."""
        p = self.out / "ask" / "aliases.json"
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
        from ownership.collector.scrapers.bvmt_link import Resolver
        r = Resolver(self.out)
        al = defaultdict(set)
        for sid, names in r.alias.items():
            al[sid] |= set(names)
        for t, sid in r.ticker.items():
            al[sid].add(t)
        d = {k: sorted(v) for k, v in al.items()}
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
        return d

    @shared_cache
    def _name_key(self) -> dict:
        d = defaultdict(set)
        for k, i in zip(*self._names):
            d[k].add(i)
        return d

    GENERIC = set("""conseil administration assemblee generale ordinaire extraordinaire societe societes groupe group banque
    bank capital fonds fund funds board actions actionnaires direction general president directeur sa the of d de la le les
    l du des who what which why how comment pourquoi qui quoi""".split())

    # tickers / short names of listed companies that are also ordinary words: a company only when written with a capital
    # ("who sits on its board" is not about SITS)
    WORDLIKE = set("ab al ami bs cc cell city mag oth sam sits smart sta tre".split())

    def mentions(self, text: str) -> list[str]:
        return [i for _, _, i in self.mention_spans(text)]

    def mention_spans(self, text: str) -> list[tuple[int, int, str]]:
        """Companies named in a sentence: the longest word sequences equal to a known name / ticker (listed first),
        as (start, end) character spans + node id."""
        spans = [(m.start(), m.end()) for m in re.finditer(r"[\w'’&.-]+", text)]
        raw = [text[a:b] for a, b in spans]
        words = [fold(w) for w in raw]
        found, used = [], set()
        for n in range(6, 0, -1):
            for a in range(len(words) - n + 1):
                if any(x in used for x in range(a, a + n)):
                    continue
                k = " ".join(w for w in words[a:a + n] if w)
                ids = self._name_key.get(k)
                if not ids or len(k) < 2:
                    continue
                best = sorted(ids, key=lambda i: (KIND_RANK.get(self.kind.get(i, ""), 9), -self.degree(i)))[0]
                strong = (self.kind.get(best) in ("listed", "state") and not (n == 1 and k in self.WORDLIKE and raw[a].islower())) \
                    or n > 1 or raw[a].isupper() or raw[a][:1].isupper()
                if strong and not set(k.split()) <= self.GENERIC:
                    found.append((spans[a][0], spans[a + n - 1][1], best))
                    used.update(range(a, a + n))
        return sorted(found)

    def degree(self, i: str) -> int:
        return len(self.by_node.get(i, ()))

    def find(self, query: str, limit: int = 8, kinds: list[str] | None = None) -> list[dict]:
        """Candidate nodes for a name typed by a user (typos, partial names, tickers)."""
        from rapidfuzz import fuzz, process
        q = fold(query)
        if not q:
            return []
        keys, ids = self._names
        best: dict[str, float] = {}
        tick = {fold(r.get("ticker")): i for i, r in self.nodes.items() if r.get("ticker")}
        if q in tick:
            best[tick[q]] = 100.0
        words = q.split()
        for k, i in zip(keys, ids):          # tiers: ticker 100 > same name 98 > every word 85-90 > close spelling <= 80
            if k == q:
                best[i] = max(best.get(i, 0), 98.0)
            elif all(re.search(rf"\b{re.escape(w)}", k) for w in words):
                best[i] = max(best.get(i, 0), 90.0 - min(5, len(k.split()) - len(words)))
        if len(q) > 3:
            for k, s, j in process.extract(q, keys, scorer=fuzz.token_sort_ratio, limit=60, score_cutoff=80):
                i = ids[j]
                best[i] = max(best.get(i, 0), s - 20)
        out = []
        for i, s in best.items():
            k = self.kind.get(i, "")
            if kinds and k not in kinds:
                continue
            out.append((s + (2 if k == "listed" else 0) + min(2, self.degree(i) / 200), i))
        out.sort(key=lambda t: (-t[0], KIND_RANK.get(self.kind.get(t[1], ""), 9)))
        return [{"id": i, "name": self.name(i), "kind": self.kind.get(i, ""), "ticker": self.nodes.get(i, {}).get("ticker", ""),
                 "sector": self.nodes.get(i, {}).get("sector", ""), "n_records": self.degree(i), "score": round(s, 1)}
                for s, i in out[:limit]]

    def resolve(self, name_or_id: str) -> tuple[str | None, list[dict]]:
        """A node id, or (None, candidates) when the name is unknown or ambiguous."""
        if name_or_id in self.nodes or name_or_id in self.by_node:
            return name_or_id, []
        c = self.find(name_or_id)
        if not c:
            return None, []
        if len(fold(name_or_id)) <= 3 and not (c[0]["score"] >= 100 and c[0]["kind"] == "listed"):
            return None, c                             # "TL", "BT": only an exact listed ticker is taken without asking
        if c[0]["kind"] != "listed" and any(x["kind"] == "listed" and x["score"] >= c[0]["score"] - 6 for x in c[1:3]):
            return None, c                             # "ENNAKL": a loose name next to a listed company -> ask which
        if len(c) == 1 or c[0]["score"] - c[1]["score"] >= 4 or (c[0]["kind"] == "listed" and c[0]["score"] >= 100
                                                                 and c[1]["kind"] != "listed"):
            return c[0]["id"], c
        return None, c

    # ---- evidence -------------------------------------------------------------------------------------------------
    def ref(self, item: dict, prefix: str = "E") -> str:
        key = (prefix, item.get("doc"), item.get("date"), (item.get("quote") or "")[:80], item.get("about", ""))
        if key not in self._ref_of:
            r = f"{prefix}{max((int(k[len(prefix):]) for k in self.refs if k.startswith(prefix)), default=0) + 1}"
            self._ref_of[key] = r
            self.refs[r] = item
        return self._ref_of[key]

    def _evidence(self, e: dict) -> dict:
        label, href = evidence(e["source"], e["evidence"], self.out)
        q = re.sub(r"\s+", " ", e["a"].get("quote", "")).strip()
        item = {"source": SOURCE_LABEL.get(e["source"], e["source"]), "doc": label, "date": e["date"],
                "quote": q[:300] + ("…" if len(q) > 300 else ""), "link": href or (e["evidence"] if e["evidence"].startswith("http") else ""),
                "about": f"{self.name(e['src'])} {VERB.get(e['type'], e['type'])} {self.name(e['dst'])}"}
        item["ref"] = self.ref(item)
        return item

    # ---- ties -----------------------------------------------------------------------------------------------------
    def section(self, company: str, section: str, date: str | None = None, include_ended: bool = False,
                limit: int = 40) -> dict:
        i, cand = self.resolve(company)
        if not i:
            return {"error": "company not found or ambiguous", "candidates": cand}
        want = SECTIONS[section]
        groups = defaultdict(list)                     # one row per other party (all its kinds of tie together)
        for k in self.by_node.get(i, ()):
            e = self.edges[k]
            for t, side in want:
                if e["type"] != t:
                    continue
                if side in ("src", "both") and e["src"] == i:
                    groups[e["dst"]].append(e)
                if side in ("dst", "both") and e["dst"] == i and e["src"] != i:
                    groups[e["src"]].append(e)

        def val(e):                                     # a fund's position: % of the fund's assets (attrs)
            return (num(e["a"].get("pct_net_assets")) or None) if e["type"] == "fund_holds" else num(e["value"])
        prio = {t: n for n, (t, _) in enumerate(want)}  # the section's main kind of tie first (shareholder before threshold)
        rows = []
        for other, es in groups.items():
            live = [e for e in es if in_force(e, date)]
            if date is not None and not live:
                continue
            st = {e["status"] for e in live or es}
            status = "now" if "current" in st else ("unknown" if "unknown" in st or "" in st else "ended")
            if date is None and status == "ended" and not include_ended:
                continue
            use = live or es
            latest = max(use, key=lambda e: (e["date"], val(e) is not None))
            withv = [e for e in use if val(e) is not None and (e["type"] != "shareholder_of" or e["unit"].startswith("% capital")
                                                               or not any(x["unit"].startswith("% capital") for x in use))]
            fig = min(withv, key=lambda e: (prio.get(e["type"], 9), "" if e["status"] == "current" else "1",
                                            "".join(chr(255 - ord(c)) for c in e["date"]))) if withv else None
            froms = [e["valid_from"] or e["date"] for e in es if e["valid_from"] or e["date"]]
            tos = [e["valid_to"] for e in es if e["valid_to"]]
            rels = []
            for e in sorted(use, key=lambda e: prio.get(e["type"], 9)):
                r = f"{self.name(e['src'])} {VERB.get(e['type'], e['type'])} {self.name(e['dst'])}"
                if r not in rels:
                    rels.append(r)
            row = {"other": self.name(other), "other_id": other, "other_kind": self.kind.get(other, ""),
                   "relation": "; ".join(rels[:3]), "types": sorted({e["type"] for e in use}, key=lambda t: prio.get(t, 9)),
                   "role": next((e["a"]["role"] for e in sorted(use, key=lambda e: e["date"], reverse=True) if e["a"].get("role")), ""),
                   "status": status if date is None else "in force on " + date,
                   "since": min(froms) if froms else "", "until": max(tos) if tos and status == "ended" else "",
                   "last_seen": max(e["date"] for e in es), "n_documents": len({(e["evidence"], e["date"]) for e in es}),
                   "_es": es}
            if fig:
                row["value"] = val(fig)
                row["unit"] = "% of the fund's assets" if fig["type"] == "fund_holds" else \
                    (fig["unit"] or ("%" if fig["type"] == "subsidiary_of" else ""))
                row["value_date"] = fig["date"]
            rows.append(row)
        rows.sort(key=lambda r: (r["status"] not in ("now",) and not r["status"].startswith("in force"),
                                 -(r.get("value") or 0) if isinstance(r.get("value"), (int, float)) else 0, -r["n_documents"]))
        for r in rows[:limit]:                          # evidence only for the rows returned (refs stay few)
            ev, seen = [], set()
            for e in sorted(r["_es"], key=lambda e: e["date"], reverse=True):
                if (e["evidence"], e["date"]) in seen:
                    continue
                seen.add((e["evidence"], e["date"]))
                ev.append(self._evidence(e))
                if len(ev) == 3:
                    break
            r["evidence"] = ev
        for r in rows:
            r.pop("_es")
        return {"company": self.name(i), "id": i, "section": section, "as_of": date or "now (ties not ended)",
                "n": len(rows), "rows": rows[:limit], "more": max(0, len(rows) - limit)}

    # ---- overview -------------------------------------------------------------------------------------------------
    def overview(self, company: str) -> dict:
        i, cand = self.resolve(company)
        if not i:
            return {"error": "company not found or ambiguous", "candidates": cand}
        r = self.nodes.get(i, {})
        out = {"id": i, "name": self.name(i), "kind": self.kind.get(i, ""), "ticker": r.get("ticker", ""),
               "sector": r.get("sector", ""), "registry_id": r.get("rne_iu", ""), "registry_name": r.get("rne_name", ""),
               "created": r.get("rne_creation_year", ""), "country": r.get("country", "")}
        for k in ("closure_stage", "closure_date", "insolvency_date", "rne_state", "rne_legal_form", "rne_activity",
                  "rne_city"):
            if r.get(k):
                out[k] = r[k]
        counts = {}
        for s in SECTIONS:
            n = self.section(i, s, limit=0)["n"]
            if n:
                counts[s] = n
        out["ties_now_by_section"] = counts
        g = self.group_of(i)
        if g:
            out["group"] = {"top": g["top"], "members": g["n_members"]}
        if self.kind.get(i) == "listed":
            out["next_official_publication"] = self.publications(i).get("next", "")
            p = self.prices(i)
            if "last_close" in p:
                out["last_close"], out["last_price_date"] = p["last_close"], p["last_date"]
        out["data_date"] = self.data_date
        return out

    # ---- groups ---------------------------------------------------------------------------------------------------
    @shared_cache
    def groups(self) -> list[dict]:
        e = pd.DataFrame([{k: v for k, v in x.items() if k != "a"} | {"attrs": "; ".join(f"{a}={b}" for a, b in x["a"].items())}
                          for x in self.edges if x["type"] in ("shareholder_of", "subsidiary_of")])
        return control_groups(e, self.kind, TODAY)

    def group_of(self, company: str) -> dict:
        i, cand = self.resolve(company)
        if not i:
            return {}
        for g in self.groups:
            ids = [m[0] for m in g["members"]]
            if i in ids:
                members, path = [], []
                for m, d, p in g["members"][:60]:      # depth-first order: the parent is the last member one level up
                    path = path[:d] + [m]
                    row = {"name": self.name(m), "id": m, "level": d, "pct": p, "listed": self.kind.get(m) == "listed"}
                    if d:
                        e = self._control_edge(path[d - 1], m)
                        if e:
                            row["evidence"] = [self._evidence(e)]
                    members.append(row)
                return {"top": self.name(g["root"]), "top_id": g["root"], "n_members": g["n"], "listed_members": g["listed"],
                        "members": members,
                        "note": "control = more than 50 % or a consolidated subsidiary, seen in the last 5 years"}
        return {}

    def _control_edge(self, parent: str, child: str) -> dict | None:
        es = [self.edges[k] for k in self.by_node.get(child, ())
              if (self.edges[k]["type"] == "shareholder_of" and self.edges[k]["src"] == parent and self.edges[k]["dst"] == child)
              or (self.edges[k]["type"] == "subsidiary_of" and self.edges[k]["src"] == child and self.edges[k]["dst"] == parent)]
        return max(es, key=lambda e: (e["status"] != "ended", e["date"])) if es else None

    # ---- connections ----------------------------------------------------------------------------------------------
    @shared_cache
    def adj(self) -> dict:
        a = defaultdict(lambda: defaultdict(list))
        for k, e in enumerate(self.edges):
            if e["status"] == "ended" or e["type"] in PATH_SKIP or e["src"] == e["dst"]:
                continue
            a[e["src"]][e["dst"]].append(k)
            a[e["dst"]][e["src"]].append(k)
        return a

    @staticmethod
    def step_weight(e: dict) -> float:
        t = e["type"]
        v = num(e["value"]) if (e["unit"] or "").startswith("% capital") or t == "subsidiary_of" else None
        if t in ("subsidiary_of", "absorbed_by"):
            return 1.0
        if t in ("shareholder_of", "threshold_crossing"):
            return 0.4 if not v or v <= 0 else 1.0 if v > 50 else 0.8 if v >= 20 else 0.5 if v >= 5 else 0.2
        if t in ("board_member_of", "board_seat_for"):
            return 0.7
        if t in ("lender_to", "guarantor_of"):
            return 0.5
        return 0.2 if t == "fund_holds" else 0.35

    def connections(self, a: str, b: str, max_steps: int = 6, people: bool = True, funds: bool = False,
                    state: bool = True, limit: int = 6) -> dict:
        ia, ca = self.resolve(a)
        ib, cb = self.resolve(b)
        if not ia or not ib:
            return {"error": "company not found or ambiguous", "candidates_a": ca if not ia else [], "candidates_b": cb if not ib else []}

        def ok(v):
            k = self.kind.get(v, "")
            return v in (ia, ib) or not ((k == "person" and not people) or (k == "fund" and not funds) or (k == "state" and not state))

        def bfs(s):
            d, front = {s: 0}, [s]
            for k in range(1, max_steps + 1):
                nxt = []
                for u in front:
                    for v in self.adj.get(u, {}):
                        if v not in d and ok(v):
                            d[v] = k
                            nxt.append(v)
                front = nxt
            return d
        da, db = bfs(ia), bfs(ib)
        if ib not in da:
            return {"from": self.name(ia), "to": self.name(ib), "chains": [], "note": f"no chain of at most {max_steps} ties in force"}
        D, paths = da[ib], []

        def walk(u, path):
            if len(paths) >= 60:
                return
            if u == ib:
                paths.append(list(path))
                return
            k = da[u]
            for v in sorted(x for x in self.adj.get(u, {}) if da.get(x) == k + 1 and db.get(x) == D - k - 1):
                path.append(v)
                walk(v, path)
                path.pop()
        walk(ia, [ia])

        def best(u, v):
            es = [self.edges[k] for k in self.adj[u][v]]
            return max(es, key=lambda e: (self.step_weight(e), e["status"] == "current", e["date"]))
        scored = []
        for p in paths:
            steps = [best(u, v) for u, v in zip(p, p[1:])]
            w = [self.step_weight(e) for e in steps]
            scored.append((min(w), sum(w), p, steps))
        scored.sort(key=lambda x: (-x[0], -x[1]))
        chains = []
        for wmin, _, p, steps in scored[:limit]:
            chains.append({"strength_of_weakest_step": wmin, "path": [self.name(x) for x in p],
                           "steps": [{"says": f"{self.name(e['src'])} {VERB.get(e['type'], e['type'])} {self.name(e['dst'])}"
                                      + (f" ({num(e['value'])} {e['unit']})" if num(e['value']) is not None and e['unit'] else ""),
                                      "status": e["status"] or "unknown", "evidence": [self._evidence(e)]} for e in steps]})
        return {"from": self.name(ia), "to": self.name(ib), "steps": D, "n_chains_found": len(paths), "chains": chains,
                "note": "ties not ended; audit firms, court claims and market services are not used as steps"}

    def listed_ties(self, company: str, now_only: bool = True) -> dict:
        i, cand = self.resolve(company)
        if not i:
            return {"error": "company not found or ambiguous", "candidates": cand}
        p = pd.read_csv(self.out / "graph" / "listed_links.csv", dtype=str, keep_default_na=False)
        p = p[(p.a == i) | (p.b == i)]
        rows = defaultdict(list)
        for r in p.to_dict("records"):
            other = r["b"] if r["a"] == i else r["a"]
            rows[other].append({"link": r["link"], "via": r["via_name"] or r["via"], "value": r["value"], "date": r["date"],
                                "status": r["status"], "same_time": r["overlap"]})
        out = []
        for o, l in rows.items():
            now = any(x["status"] in ("current", "now") for x in l)
            if now_only and not now:
                continue
            out.append({"company": self.name(o), "id": o, "tied_now": now, "reasons": l[:6]})
        out.sort(key=lambda r: (not r["tied_now"], -len(r["reasons"])))
        return {"company": self.name(i), "listed_companies": out, "n": len(out)}

    # ---- funds ----------------------------------------------------------------------------------------------------
    def funds_holding(self, company: str) -> dict:
        res = self.section(company, "funds")
        if "error" in res:
            return res
        p = self.out / "cmf" / "fund_positions_by_stock.csv"
        if p.exists():
            f = pd.read_csv(p, dtype=str, keep_default_na=False)
            f = f[f.security_id == res["id"]].sort_values("date")
            ye = f[f.date.str.endswith("12-31")].tail(6)
            res["year_end_positions"] = [{"date": r["date"], "n_funds": r["n_funds"], "shares_held": r["shares_held_adj"],
                                          "change_vs_previous_year_end": r["yoy_change_shares"],
                                          "funds_buying": r["yoy_funds_buying"], "funds_selling": r["yoy_funds_selling"]}
                                         for r in ye.to_dict("records")]
            res["note"] = "value = share of the FUND's assets, not of the company; positions from funds' published statements"
        return res

    # ---- market ---------------------------------------------------------------------------------------------------
    @shared_cache
    def _prices(self) -> pd.DataFrame:
        p = self.out / "bvmt" / "prices_history_plus.csv"
        cols = ["date", "security_id", "close", "ref_price", "volume", "turnover_tnd", "flag"]
        return pd.read_csv(p, low_memory=False, usecols=cols) if p.exists() else pd.DataFrame(columns=cols)

    def prices(self, company: str, start: str | None = None, end: str | None = None) -> dict:
        i, cand = self.resolve(company)
        if not i:
            return {"error": "company not found or ambiguous", "candidates": cand}
        p = self._prices[self._prices.security_id == i]
        if not len(p):
            return {"company": self.name(i), "error": "no share prices (not a listed share)"}
        last = p.iloc[-1]
        out = {"company": self.name(i), "last_date": last.date, "last_close": float(last.close)}
        if start or end:
            q = p[(p.date >= (start or "0000")) & (p.date <= (end or "9999"))].dropna(subset=["close"])
            if len(q):
                out.update(period=[q.date.iloc[0], q.date.iloc[-1]], first_close=float(q.close.iloc[0]),
                           last_close_in_period=float(q.close.iloc[-1]),
                           change_pct=round(100 * (q.close.iloc[-1] / q.close.iloc[0] - 1), 2),
                           high=float(q.close.max()), low=float(q.close.min()),
                           volume_shares=float(q.volume.fillna(0).sum()), turnover_tnd=float(q.turnover_tnd.fillna(0).sum()),
                           note="closes are not adjusted for dividends / bonus issues inside the period")
                if len(q) <= 31:
                    out["days"] = [{"date": r.date, "close": r.close, "reference": r.ref_price, "volume": r.volume}
                                   for r in q.itertuples()]
        return out

    def shocks(self, company: str, start: str | None = None, end: str | None = None) -> dict:
        i, cand = self.resolve(company)
        if not i:
            return {"error": "company not found or ambiguous", "candidates": cand}
        c = self.out / "contagion"
        rows = []
        causes = {}
        if (c / "shock_causes.csv").exists():
            sc = pd.read_csv(c / "shock_causes.csv", dtype=str, keep_default_na=False)
            causes = {(r["security_id"], r["date"], r["kind"]): r for r in sc[sc.security_id == i].to_dict("records")}
        for nm in ("down", "up"):
            s = pd.read_csv(c / f"shocks_{nm}.csv", dtype=str, keep_default_na=False)
            for r in s[s.security_id == i].to_dict("records"):
                if (start and r["date"] < start) or (end and r["date"] > end):
                    continue
                row = {"date": r["date"], "direction": nm, "move_vs_market_pct": round(100 * float(r["move"]), 2),
                       "move_3_days_pct": round(100 * float(r["move3"]), 2) if r["move3"] else None}
                k = causes.get((i, r["date"], r["kind"]))
                if k:
                    row["cause"] = k["cause"]
                    row["summary"] = k["summary"]
                    if k["quote"] and k.get("verified", "1") != "0":
                        item = {"source": "documents around the shock (" + k["doc_kind"] + ")", "doc": k["doc_kind"] + " " + k["doc"],
                                "date": k["doc_date"], "quote": k["quote"][:300], "about": f"cause of the {nm} move of {self.name(i)} on {r['date']}"}
                        item["ref"] = self.ref(item)
                        row["evidence"] = [item]
                rows.append(row)
        rows.sort(key=lambda r: r["date"], reverse=True)
        return {"company": self.name(i), "shocks": rows[:40], "n": len(rows),
                "definition": "a day (or 3 days) when the share moved at least 3 times its usual daily swing beyond the market"}

    def forecast(self, company: str, shock_pct: float = -10.0, date: str | None = None) -> dict:
        i, cand = self.resolve(company)
        if not i:
            return {"error": "company not found or ambiguous", "candidates": cand}
        from ownership.engine.contagion.engine import predict
        d = predict(self.out, i, date or TODAY, shock_pct / 100.0)
        from ownership.engine.guide import KINDS_USED
        rows, other = [], []
        for r in d.to_dict("records"):
            if r.get("used_kind"):
                rows.append({"company": r["company"], "id": r["id"],
                             "tie_used": KINDS_USED.get(r["used_kind"], r["used_kind"]),
                             "expected_move_pct_6_days": round(100 * r["expected_move_d0_5"], 2),
                             "range_95_pct": sorted([round(100 * r["low"], 2), round(100 * r["high"], 2)]),
                             "percent_of_that_move_on_day_0": round(100 * r["share_day0"]) if r.get("share_day0") == r.get("share_day0") else None,
                             "next_official_publication": r.get("next_publication", "")})
            else:
                other.append(r["company"])
        way = "falls" if shock_pct < 0 else "rises"
        return {"scenario": f"{self.name(i)} {way} {abs(shock_pct):g} % beyond the market", "company": self.name(i),
                "shock_pct": shock_pct, "date": date or TODAY, "forecasts": rows,
                "tied_but_no_measurable_effect": other[:30],
                "note": "average effects measured on 2004-2026 shocks; right on average, noisy for one company"}

    def dividends(self, company: str) -> dict:
        i, cand = self.resolve(company)
        if not i:
            return {"error": "company not found or ambiguous", "candidates": cand}
        rows = []
        for f, dcol, acol in (("dividends_history.csv", "date", "amount_tnd"), ("calendar_dividends.csv", None, None)):
            p = self.out / "bvmt" / f
            if not p.exists():
                continue
            d = pd.read_csv(p, dtype=str, keep_default_na=False)
            sid = "security_id" if "security_id" in d else "isin"
            d = d[d[sid] == i]
            for r in d.to_dict("records"):
                date = r.get("date") or r.get("ex_date") or ""
                amt = r.get("amount_tnd") or r.get("amount") or r.get("dividend") or ""
                rows.append({"ex_date": date, "amount_tnd_per_share": amt})
        seen, out = set(), []
        for r in sorted(rows, key=lambda r: r["ex_date"], reverse=True):
            if r["ex_date"] and r["ex_date"] not in seen:
                seen.add(r["ex_date"])
                out.append(r)
        return {"company": self.name(i), "dividends": out[:30]}

    def publications(self, company: str) -> dict:
        i, cand = self.resolve(company)
        if not i:
            return {"error": "company not found or ambiguous", "candidates": cand}
        dc = self._calendar
        d = dc[dc.security_id == i].sort_values("best_published")
        past = d[d.best_published <= TODAY]
        nxt = d[d.best_published > TODAY]
        from ownership.engine.guide import next_publication
        return {"company": self.name(i), "next": next_publication(dc, i, TODAY),
                "recent": [{"published": r["best_published"], "what": r["doc_type"], "period_end": r["period_end"],
                            "title": r["title"]} for r in past.tail(8).iloc[::-1].to_dict("records")],
                "already_scheduled": [{"published": r["best_published"], "what": r["doc_type"]} for r in nxt.to_dict("records")]}

    @shared_cache
    def _calendar(self) -> pd.DataFrame:
        p = self.out / "bvmt" / "disclosure_calendar.csv"
        if not p.exists():
            return pd.DataFrame(columns=["security_id", "best_published", "doc_type", "period_end", "title"])
        dc = pd.read_csv(p, dtype=str, keep_default_na=False)
        return dc[dc.doc_type.isin(["quarterly_indicators", "annual_fs", "half_year_fs", "fs"])]

    def events(self, company: str) -> dict:
        """Dated company events from the Official Gazette (needs a registry id), plus closure / insolvency."""
        i, cand = self.resolve(company)
        if not i:
            return {"error": "company not found or ambiguous", "candidates": cand}
        r = self.nodes.get(i, {})
        iu = (r.get("rne_iu") or "").lstrip("0")
        out = {"company": self.name(i)}
        for k in ("closure_stage", "closure_date", "insolvency_date"):
            if r.get(k):
                out[k] = r[k]
        if not iu:
            out["events"] = []
            out["note"] = "no registry id known for this company: Official Gazette events cannot be listed by id"
            return out
        ev = self._events
        e = ev[ev.unique_id.str.lstrip("0") == iu].sort_values("published", ascending=False)
        rows = []
        for x in e.head(40).to_dict("records"):
            item = {"source": "Official Gazette (JORT) notice", "doc": x["notice_id"], "date": x["published"], "quote": "",
                    "link": x["notice_url"], "about": f"{x['event']} {x['stage']}".strip() + f" of {self.name(i)}"}
            item["ref"] = self.ref(item)
            rows.append({"date": x["published"], "event": x["event"], "stage": x["stage"],
                         "capital_tnd": x["capital_tnd"], "ref": item["ref"]})
        out["events"] = rows
        out["note"] = "from 2019 company notices are published by the registry (RNE), not the Official Gazette: few events after 2019"
        return out

    @shared_cache
    def _events(self) -> pd.DataFrame:
        return pd.read_csv(self.out / "jort" / "company_events.csv", dtype=str, keep_default_na=False,
                           usecols=["unique_id", "event", "stage", "published", "capital_tnd", "notice_id", "notice_url"])

    # ---- names for document search ---------------------------------------------------------------------------------
    def names_for_search(self, company: str) -> tuple[str | None, list[str]]:
        i, _ = self.resolve(company)
        if not i:
            return None, [company]
        keys, ids = self._names
        v = {k for k, j in zip(keys, ids) if j == i}
        t = fold(self.nodes.get(i, {}).get("ticker"))
        v = {x for x in v if (len(x) >= 4 or x == t) and not re.search(r"\b\d+\b", x)}
        return i, sorted(v, key=len)[:12]
