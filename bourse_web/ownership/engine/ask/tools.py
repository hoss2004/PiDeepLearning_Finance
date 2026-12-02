"""The tools an LLM can call (OpenAI function-calling format, understood by Ollama, Groq, Gemini, OpenRouter...), and
`call()` that runs one on the data. Every result is JSON; evidence items carry a reference ("E3" for a graph record,
"D2" for a document passage) that the answer cites and the session report lists."""
from __future__ import annotations

import json
from pathlib import Path

from ownership.engine.ask.index import search
from ownership.engine.ask.store import Store

COMPANY = {"type": "string", "description": "name as written by the user, or an id from an earlier result"}
DATE = {"type": "string", "description": "YYYY-MM-DD: as of that day (omit = today)"}
ENDED = {"type": "boolean", "description": "include ended ties"}
KINDS = {"owners": "owners", "holdings": "holdings", "board": "board", "roles_elsewhere": "roles", "money": "money",
         "business": "business", "auditors": "auditors", "audit_clients": "clients", "court": "court"}


def _fn(name, desc, props=None, req=None):
    return {"type": "function", "function": {"name": name, "description": desc,
                                             "parameters": {"type": "object", "properties": props or {}, "required": req or []}}}


# kept short on purpose: free tiers count every token of these definitions in every request
TOOLS = [
    _fn("find_company", "Candidates for an unclear name.", {"name": {"type": "string"}}, ["name"]),
    _fn("company_overview", "Start here for a company: kind, ticker, sector, registry, closure, tie counts, group, last price.",
        {"company": COMPANY}, ["company"]),
    _fn("ties", "Ties of a company with status now/unknown/ended, period, refs. kind: owners (shareholders, parents), "
        "holdings (stakes, subsidiaries), board (directors, managers), roles_elsewhere (its seats in other companies), "
        "money (loans, guarantees, debts), business (suppliers, related parties), auditors, audit_clients, court.",
        {"company": COMPANY, "kind": {"type": "string", "enum": list(KINDS)}, "date": DATE, "include_ended": ENDED},
        ["company", "kind"]),
    _fn("group", "Business group (controlled companies, > 50 %) the company belongs to.", {"company": COMPANY}, ["company"]),
    _fn("connections", "Shortest chains of ties between two names.",
        {"a": COMPANY, "b": COMPANY, "through_people": {"type": "boolean"}, "through_funds": {"type": "boolean"}},
        ["a", "b"]),
    _fn("listed_ties", "Listed companies tied to a listed company, with reasons.", {"company": COMPANY}, ["company"]),
    _fn("funds_holding", "Investment funds holding the shares (% = of the fund's assets) and buy/sell trend.",
        {"company": COMPANY}, ["company"]),
    _fn("share_price", "Last close, or change/high/low/volume over a period.",
        {"company": COMPANY, "start": DATE, "end": DATE}, ["company"]),
    _fn("price_shocks", "Big unusual price moves and their cause.", {"company": COMPANY, "start": DATE, "end": DATE},
        ["company"]),
    _fn("contagion_forecast", "Expected 6-day move of tied listed companies if this share moves shock_pct %.",
        {"company": COMPANY, "shock_pct": {"type": "number", "description": "NEGATIVE for a fall (-10), positive for a rise"}},
        ["company"]),
    _fn("dividends", "Dividends per share.", {"company": COMPANY}, ["company"]),
    _fn("publications", "Recent and next official financial publications.", {"company": COMPANY}, ["company"]),
    _fn("company_events", "Legal events from the Official Gazette (capital, transfers, mergers, dissolution).",
        {"company": COMPANY}, ["company"]),
    _fn("search_documents", "Full-text search in the documents (mostly French: use French key words). For why / what "
        "happened / anything else. Each passage says whether its document is already in the graph.",
        {"query": {"type": "string"}, "company": COMPANY, "year_from": {"type": "integer"},
         "year_to": {"type": "integer"}}, ["query"]),
    _fn("read_document", "Read in full ONE document not yet in the graph (in_graph=false) and return its ties "
        "(owners, board, transfers...), marked provisional. Use it before concluding anything about such a document.", {"ref": {"type": "string", "description": "D reference from search_documents"}}, ["ref"]),
]
NAMES = [t["function"]["name"] for t in TOOLS]


def call(st: Store, name: str, args: dict, llm=None) -> dict:
    a = dict(args or {})
    ended = bool(a.get("include_ended"))
    if name == "find_company":
        return {"candidates": st.find(a.get("name", ""))}
    if name == "company_overview":
        return st.overview(a["company"])
    if name == "ties":                                 # one tool for every kind of tie (fewer tokens per request)
        k = KINDS.get(a.get("kind") or "owners", "owners")
        return st.section(a["company"], k, a.get("date") or None, ended, limit=int(a.get("limit") or 25))
    sec = {"owners": "owners", "holdings": "holdings", "board": "board", "roles_elsewhere": "roles",
           "money_ties": "money", "business_ties": "business"}
    if name in sec:
        return st.section(a["company"], sec[name], a.get("date") or None, ended, limit=int(a.get("limit") or 25))
    if name == "auditors":
        return st.section(a["company"], "clients" if a.get("clients") else "auditors", None, ended)
    if name == "group":
        return st.group_of(a["company"]) or {"company": a["company"], "group": None,
                                             "note": "not part of a business group found in the data"}
    if name == "connections":
        return st.connections(a["a"], a["b"], int(a.get("max_steps") or 6), a.get("through_people", True) is not False,
                              bool(a.get("through_funds", False)), a.get("through_state", True) is not False)
    if name == "listed_ties":
        return st.listed_ties(a["company"], a.get("now_only", True) is not False)
    if name == "funds_holding":
        return st.funds_holding(a["company"])
    if name == "share_price":
        return st.prices(a["company"], a.get("start"), a.get("end"))
    if name == "price_shocks":
        return st.shocks(a["company"], a.get("start"), a.get("end"))
    if name == "contagion_forecast":
        return st.forecast(a["company"], float(a.get("shock_pct") or -10), a.get("date") or None)
    if name == "dividends":
        return st.dividends(a["company"])
    if name == "publications":
        return st.publications(a["company"])
    if name == "company_events":
        return st.events(a["company"])
    if name == "read_document":
        if llm is None:
            return {"error": "reading a new document needs a model: use the cloud or gpu profile"}
        from ownership.engine.ask.provisional import read
        return read(st, a.get("ref", ""), llm)
    if name == "search_documents":
        names, cid = None, None
        if a.get("company"):
            cid, names = st.names_for_search(a["company"])
        hits = search(st.out / "ask" / "docs.sqlite", a.get("query", ""), names, a.get("year_from"), a.get("year_to"),
                      a.get("source"), int(a.get("k") or 5))
        from ownership.engine.ask.provisional import status
        res = []
        for h in hits:
            item = {"source": h["source"], "doc": h["doc"], "date": h["date"], "quote": h["snippet"][:400],
                    "link": h["link"], "about": a.get("query", ""), "doc_id": h["doc_id"]}
            item["ref"] = st.ref(item, "D")
            stt = status(st.out, h["doc_id"], h["source"])
            res.append({"ref": item["ref"], "source": h["source"], "date": h["date"], "document": h["doc"],
                        "in_graph": stt == "in_graph", "matched_passage": h["snippet"], "text_start": h["text"][:1200]})
        return {"query": a.get("query", ""), "company": st.name(cid) if cid else a.get("company", ""), "passages": res,
                "note": "" if res else "nothing found: try other (French) words, fewer words, or no company filter"}
    return {"error": f"unknown tool {name}"}


def for_llm(res: dict, rows: int = 12) -> str:
    """The slim view the model reads: few rows, one short quote, refs only (the full evidence stays in the session)."""
    r = json.loads(json.dumps(res, ensure_ascii=False, default=str))
    for key in ("rows", "passages", "chains", "listed_companies", "shocks", "forecasts", "members", "events",
                "candidates", "dividends", "days", "links"):
        v = r.get(key)
        if not isinstance(v, list):
            continue
        if len(v) > rows:
            r[key] = v[:rows]
            r["not_shown"] = len(v) - rows + int(r.get("more") or 0)
        for x in r[key]:
            if not isinstance(x, dict):
                continue
            for f in ("other_kind", "types", "link", "score", "about"):
                x.pop(f, None)
            if isinstance(x.get("evidence"), list):
                ev = x.pop("evidence")
                x["refs"] = [e["ref"] for e in ev]
                q = next((e["quote"] for e in ev if e.get("quote")), "")
                if q:
                    x["quote"] = q[:160]
            for st in x.get("steps", []) if isinstance(x.get("steps"), list) else []:
                if isinstance(st.get("evidence"), list):
                    st["refs"] = [e["ref"] for e in st.pop("evidence")]
            if "matched_passage" in x:
                x["matched_passage"] = x["matched_passage"][:350]
                x["text_start"] = x.get("text_start", "")[:350]
    r.pop("more", None)
    return compact(r, 4500)


def compact(res: dict, limit: int = 9000) -> str:
    """Tool result as JSON for the model, shortened if large (fewer rows / evidence; free tiers count tokens)."""
    s = json.dumps(res, ensure_ascii=False, default=str)
    if len(s) <= limit:
        return s
    r = json.loads(s)
    for key in ("rows", "passages", "chains", "listed_companies", "shocks", "forecasts", "members", "events", "candidates"):
        if isinstance(r.get(key), list):
            for x in r[key]:
                if isinstance(x, dict):
                    if isinstance(x.get("evidence"), list):
                        x["evidence"] = x["evidence"][:1]
                    if "text_start" in x:
                        x["text_start"] = x["text_start"][:500]
            while len(json.dumps(r, ensure_ascii=False)) > limit and len(r[key]) > 3:
                r[key] = r[key][: max(3, len(r[key]) * 2 // 3)]
                r["truncated"] = "list shortened; ask for fewer / a date to see others"
    return json.dumps(r, ensure_ascii=False)[:limit + 2000]
