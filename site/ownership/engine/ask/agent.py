"""The question loop: a question -> the LLM picks tools -> tools run on the local data -> the LLM writes the answer
citing the evidence references -> the answer is checked (every cited reference must come from a tool result) ->
data-based follow-up suggestions. Every turn is saved to <out>/ask/sessions/<id>.json (for the session report).

Profiles (where the model runs; the data and the search always stay local):
  gpu    Ollama on this machine (default model gpt-oss:20b; needs a GPU with ~16 GB)
  cloud  a free online API: groq (default), openrouter, gemini (needs a free key in .env or the environment)
  none   no LLM: simple questions are routed to the tools by rules and the results are printed as text
"""
from __future__ import annotations

import json
import os
import re
import time
import uuid
from pathlib import Path

from ownership.engine.ask.store import Store
from ownership.engine.ask.tools import NAMES, TOOLS, call, for_llm

SYSTEM = """You answer questions about Tunisian companies: the companies listed on the Tunis stock exchange (BVMT) and the \
unlisted companies, people, funds and the State tied to them. The data comes from public documents (exchange pages \
and bulletins, the Official Gazette JORT, annual reports, the market regulator CMF's bulletins) collected up to {date}.

Rules:
1. Every fact must come from a tool result in this conversation. Never use your own knowledge for facts about these \
companies, people, figures or dates. If the tools return nothing, say so plainly.
2. After each fact, cite its own reference(s) from the tool results in square brackets: [E3], [D2] (in tables: a \
column with the reference of each row). Never write ranges like [E3]-[E9]. Only cite references that appear in tool results.
3. If a tool says a name is not found or ambiguous, look at the candidates: if one clearly matches the question, call \
the tool again with its id; otherwise ask the user which one they mean (list the candidates briefly).
4. Statuses: "now" = the tie is in force; "unknown" = seen in documents, no proof it ended (say when it was last seen); \
"ended". Give dates ("since 2016", "seen in 2021").
5. "% capital" is a share of the company's capital. A fund's value is a share of the FUND's own assets, not of the company. \
Figures come from different documents and dates (value_date): give the date of each figure, do not add them up, and \
warn when they overlap (a group and the companies inside it can both appear as owners).
6. Contagion forecasts are average effects measured on past shocks: right on average, uncertain for one company. Say so.
7. Answer in the language of the user's LAST question (English question -> English answer), even when the documents are in French. Be short and clear; use a list or a small table when there are several items. Do not \
show internal ids unless asked.
10. A search passage is only an EXCERPT: never say a document does not mention something unless you read it. A passage \
with in_graph=false comes from a document the graph has not read yet: when the question is about owners, board, \
appointments, transfers or other ties, call read_document on it (most relevant first, at most 3) and present what it \
returns as PROVISIONAL (read just now, not yet in the graph), citing [P..]. If it returns no links, say the document \
was read and names no such tie.
8. For a company in general ("tell me about X") call company_overview first, then the ties you need. For "why" / \
"what happened" use price_shocks and search_documents (French key words work best).
9. Contagion: a fall is a NEGATIVE shock_pct. Repeat the tool's "scenario" and give each expected move with its sign.
Today is {today}."""

MAX_STEPS = 8


def load_env(root: Path):
    """KEY=VALUE lines of <root>/.env into the environment (never overrides what is already set)."""
    p = root / ".env"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            m = re.match(r"\s*([A-Z0-9_]+)\s*=\s*(.*)\s*$", line)
            if m and not line.lstrip().startswith("#"):
                os.environ.setdefault(m.group(1), m.group(2).strip().strip('"').strip("'"))


def make_llm(profile: str, provider: str | None = None, model: str | None = None):
    from ownership.engine.llm import PRESETS, LLMError, OllamaLLM, OpenAICompatLLM
    if profile == "none":
        return None
    if profile == "gpu":
        base = os.environ.get("OLLAMA_URL", "http://localhost:11434")
        return OllamaLLM(base, model or os.environ.get("ASK_MODEL") or "gpt-oss:20b", timeout=600)
    if profile == "cloud":
        provider = provider or os.environ.get("ASK_PROVIDER") or "groq"
        p = PRESETS[provider]
        key = os.environ.get("LLM_API_KEY") or (os.environ.get(p["key_env"]) if p["key_env"] else None)
        if p["key_env"] and not key:
            raise LLMError(f"cloud profile: put {p['key_env']}=<your free key> in the file .env (project folder)")
        model = model or os.environ.get("ASK_MODEL") or {"groq": "openai/gpt-oss-120b", "openrouter": "openai/gpt-oss-20b:free",
                                                          "gemini": "gemini-2.5-flash"}.get(provider) or p["model"]
        rpm = float(os.environ.get("LLM_RPM", "20"))
        extra = {"reasoning_effort": "low"} if "gpt-oss" in model and provider == "groq" else {}
        return OpenAICompatLLM(p["base_url"], model, api_key=key, rpm=rpm, max_tokens=2000, timeout=180, extra_body=extra)
    raise ValueError(f"unknown profile {profile}")


# ---- answers without an LLM (profile none) ------------------------------------------------------------------------
ROUTES = [  # (pattern, tool, how to read the arguments)
    (r"augmentation|cession|nomination|fusion|absorption|dissolution|liquidation|faillite|what happened|que s.est|"
     r"announce|annonce", "search_documents", "search"),
    (r"\b(connect|connected|connection|link|linked|lien|reli[ée]s?|between|entre)\b", "connections", "two"),
    (r"\b(board|director|directors|conseil|administrat|dirigeant|ceo|pdg|chairman|manag)", "board", "one"),
    (r"\b(fund|funds|fonds|sicav|fcp|opcvm)\b", "funds_holding", "one"),
    (r"\b(group|groupe)\b", "group", "one"),
    (r"\b(own|owns|owned|owner|owners|shareholder|actionna|d[ée]tient|poss[eè]de|capital)\b", "owners", "one"),
    (r"\b(subsidiar|filiale|holdings?|participation)", "holdings", "one"),
    (r"\b(audit|commissaire)", "auditors", "one"),
    (r"\b(loan|lend|guarant|debt|pr[eê]t|caution|cr[ée]ance|dette)", "money_ties", "one"),
    (r"\b(supplier|customer|client|fournisseur|related|conventions?)\b", "business_ties", "one"),
    (r"\b(if .*(fall|drop|rise|jump)|forecast|contagion|impact|affect)", "contagion_forecast", "one"),
    (r"\b(why|pourquoi|shock|crash|chute|hausse brutale)\b", "price_shocks", "one"),
    (r"\b(price|cours|share price|stock)\b", "share_price", "one"),
    (r"\b(dividend|dividende)", "dividends", "one"),
    (r"\b(publication|results|r[ée]sultats|indicateurs|next figures)", "publications", "one"),
    (r"\b(listed companies tied|tied to|li[ée]es? [àa])", "listed_ties", "one"),
]
FILLER = re.compile(r"(?i)\b(who|what|which|how|is|are|the|of|does|do|in|on|at|to|qui|quel|quels|quelle|est|sont|les?|la|"
                    r"des?|du|et|and|a|an|me|show|tell|list|give|its|their|now|today|currently|actuellement|aujourd'hui|"
                    r"maintenant|company|companies|soci[ée]t[ée]s?|please|svp|about|sur|pour|for|with|avec)\b")


PRONOUN = re.compile(r"(?i)\b(its|it|their|them|this company|that company|sa|son|ses|leurs?|cette soci[ée]t[ée]|elle)\b")


def route(st: Store, q: str, previous: str | None = None) -> tuple[str, dict]:
    """A plain question -> (tool, arguments) by key words; the company name = what is left after the key words.
    `previous` = the company of the previous question, used for "its board", "ses filiales" ... when no name is given."""
    low = q.lower()
    date = re.search(r"\b((?:19|20)\d\d)(?:-(\d\d)-(\d\d))?\b", q)
    when = (date.group(0) if date.group(2) else f"{date.group(1)}-12-31") if date else None
    sp = st.mention_spans(q)
    named = [i for _, _, i in sp]
    if not named and previous and PRONOUN.search(q):
        named = [previous]
    low = q.lower()
    for a, b, _ in reversed(sp):                       # key words are read outside the names ("Poulina Group Holding")
        low = low[:a] + " " * (b - a) + low[b:]
    for pat, tool, kind in ROUTES:
        m = re.search(pat, low)
        if not m:
            continue
        if kind == "search":
            args = {"query": re.sub(r"\b(?:19|20)\d\d\b", " ", q)}
            if named:
                args["company"] = named[0]
                args["query"] = " ".join(w for w in args["query"].split() if not st.mentions(w) or len(w) > 25)
            if date:
                args["year_from"] = args["year_to"] = int(date.group(1))
            return tool, args
        if kind == "two" and len(named) >= 2:
            return tool, {"a": named[0], "b": named[1]}
        if kind == "one" and named:
            args = {"company": named[0]}
            if when and tool in ("owners", "holdings", "board", "roles_elsewhere"):
                args["date"] = when
            if tool == "contagion_forecast":
                pct = re.search(r"(\d+(?:[.,]\d+)?)\s*%", q)
                v = float(pct.group(1).replace(",", ".")) if pct else 10.0
                args["shock_pct"] = v if re.search(r"rise|jump|hausse|monte", low) else -v
            return tool, args
        rest = FILLER.sub(" ", re.sub(pat, " ", q, flags=re.I))
        rest = re.sub(r"[?!.,;:'\"«»]|\b(?:19|20)\d\d(?:-\d\d-\d\d)?\b", " ", rest)
        if kind == "two":
            parts = [p.strip() for p in re.split(r"(?i)\band\b|\bet\b|&|/|,", rest) if p.strip()]
            if len(parts) >= 2:
                return tool, {"a": parts[0], "b": parts[1]}
            continue
        name = " ".join(rest.split())
        if not name:
            continue
        args = {"company": name}
        if when and tool in ("owners", "holdings", "board", "roles_elsewhere"):
            args["date"] = when
        if tool == "contagion_forecast":
            pct = re.search(r"(-?\d+(?:[.,]\d+)?)\s*%", q)
            args["shock_pct"] = -abs(float(pct.group(1).replace(",", "."))) if pct and re.search(r"fall|drop|baisse|chute", low) \
                else (float(pct.group(1).replace(",", ".")) if pct else -10)
            args["company"] = re.sub(r"(?i)\b(if|si|falls?|drops?|rises?|jumps?|by|de)\b|-?\d+\s*%", " ", name).strip()
        return tool, args
    if named:
        return "company_overview", {"company": named[0]}
    name = " ".join(FILLER.sub(" ", re.sub(r"[?!.,;:]", " ", q)).split())
    i, cand = st.resolve(name) if name else (None, [])
    if i:
        return "company_overview", {"company": i}
    if cand and len(name.split()) <= 4:
        return "find_company", {"name": name}
    return "search_documents", {"query": q}


def render(tool: str, res: dict) -> str:
    """A tool result as readable text (profile none)."""
    if "error" in res:
        c = res.get("candidates") or res.get("candidates_a") or res.get("candidates_b") or []
        return res["error"] + ("\nDid you mean: " + "; ".join(f"{x['name']} ({x['kind']})" for x in c[:6]) if c else "")
    lines = []
    head = res.get("company") or res.get("name") or (f"{res.get('from')} -> {res.get('to')}" if "from" in res else "")
    if head:
        lines.append(f"{head}" + (f" — {tool.replace('_', ' ')}" + (f" (as of {res['as_of']})" if res.get("as_of") else "")))
    if "rows" in res:
        for r in res["rows"]:
            v = f" — {r['value']} {r.get('unit', '')}".rstrip() if r.get("value") is not None else ""
            role = f" ({r['role']})" if r.get("role") else ""
            per = f"since {r['since'][:4]}" if r.get("since") else ""
            per += f", until {r['until'][:4]}" if r.get("until") else ""
            refs = " ".join(f"[{e['ref']}]" for e in r.get("evidence", []))
            lines.append(f"  • {r['other']}{role}{v} · {r['status']} · {per} · {r['n_documents']} doc. {refs}")
        if res.get("more"):
            lines.append(f"  … and {res['more']} more")
        if not res["rows"]:
            lines.append("  (nothing found)")
    for key in ("chains",):
        for c in res.get(key, []):
            lines.append("  • " + " → ".join(c["path"]))
            for s in c["steps"]:
                lines.append(f"      {s['says']} ({s['status']}) [{s['evidence'][0]['ref']}]")
    if "listed_companies" in res:
        for r in res["listed_companies"]:
            lines.append(f"  • {r['company']}: " + "; ".join(f"{x['link']}" + (f" via {x['via']}" if x['via'] else "") for x in r["reasons"][:3]))
    if "members" in res:
        lines.append(f"  group headed by {res['top']} ({res['n_members']} companies)")
        for m in res["members"]:
            lines.append("    " + "  " * m["level"] + f"{m['name']}" + (f" ({m['pct']} %)" if m.get("pct") else ""))
    if "shocks" in res:
        for r in res["shocks"]:
            refs = " ".join(f"[{e['ref']}]" for e in r.get("evidence", []))
            lines.append(f"  • {r['date']} {r['direction']} {r['move_vs_market_pct']} % (3 days {r['move_3_days_pct']} %)"
                         + (f" — {r.get('cause')}: {r.get('summary', '')} {refs}" if r.get("cause") else ""))
    if "forecasts" in res:
        for r in res["forecasts"]:
            lines.append(f"  • {r['company']}: {r['expected_move_pct_6_days']} % (95 %: {r['range_95_pct']}) via {r['tie_used']}"
                         f"; next publication {r['next_official_publication']}")
        if res.get("tied_but_no_measurable_effect"):
            lines.append("  tied, no measurable effect: " + ", ".join(res["tied_but_no_measurable_effect"][:12]))
    if tool == "find_company":
        lines.append("Which one do you mean?")
        lines += [f"  • {c['name']} ({c['kind']}{', ' + c['ticker'] if c.get('ticker') else ''})" for c in res["candidates"]]
    if "passages" in res:
        for p in res["passages"]:
            lines.append(f"  • [{p['ref']}] {p['date']} — {p['document']}\n      {p['matched_passage'][:300]}")
    if "dividends" in res:
        lines += [f"  • {d['ex_date']}: {d['amount_tnd_per_share']} TND" for d in res["dividends"][:15]]
    if "events" in res:
        lines += [f"  • {e['date']} {e['event']} {e['stage']} [{e['ref']}]" for e in res["events"][:20]]
    if "last_close" in res and "rows" not in res:
        lines.append(f"  last close {res['last_close']} TND ({res.get('last_date') or res.get('last_price_date')})")
        if "change_pct" in res:
            lines.append(f"  {res['period'][0]} → {res['period'][1]}: {res['change_pct']} % (high {res['high']}, low {res['low']})")
    if tool == "company_overview":
        for k in ("kind", "ticker", "sector", "registry_id", "closure_stage", "closure_date", "insolvency_date",
                  "next_official_publication"):
            if res.get(k):
                lines.append(f"  {k.replace('_', ' ')}: {res[k]}")
        if res.get("group"):
            lines.append(f"  group: {res['group']['top']} ({res['group']['members']} companies)")
        lines.append("  ties now: " + ", ".join(f"{k} {v}" for k, v in res.get("ties_now_by_section", {}).items()))
    if "next" in res and tool == "publications":
        lines.append(f"  next: {res['next']}")
        lines += [f"  • {r['published']} {r['what']} ({r['period_end']})" for r in res["recent"][:6]]
    if "note" in res and res["note"]:
        lines.append(f"  note: {res['note']}")
    return "\n".join(lines)


def cited_refs(text: str) -> set[str]:
    """Every reference written in an answer: [E3], [E3, E7], [E31-E33] (ranges expanded), [ E72 ], or bare E3 / D2."""
    out = set()
    for a, b in re.findall(r"\b([EDP]\d+)\s*[-‑–]\s*[EDP]?(\d+)\b", text):
        if int(b) >= int(a[1:]) and int(b) - int(a[1:]) <= 50:
            out |= {f"{a[0]}{k}" for k in range(int(a[1:]), int(b) + 1)}
    return out | set(re.findall(r"\b([EDP]\d+)\b", text))


# ---- suggestions ---------------------------------------------------------------------------------------------------
def suggestions(st: Store, ids: list[str], used: set[str], n: int = 3) -> list[str]:
    """Follow-up questions the data can answer, for the companies of this turn."""
    out = []
    for i in ids[:2]:
        o = st.overview(i)
        if "error" in o:
            continue
        nm, c = o["name"], o.get("ties_now_by_section", {})
        cand = [("owners", c.get("owners"), f"Who owns {nm}?"), ("board", c.get("board"), f"Who is on the board of {nm}?"),
                ("group", o.get("group"), f"Which business group is {nm} in?"),
                ("holdings", c.get("holdings"), f"What does {nm} own?"),
                ("listed_ties", o["kind"] == "listed", f"Which listed companies are tied to {nm}?"),
                ("funds_holding", c.get("funds"), f"Which investment funds hold {nm}?"),
                ("price_shocks", o["kind"] == "listed", f"What were {nm}'s biggest price moves, and why?"),
                ("contagion_forecast", o["kind"] == "listed", f"If {nm} fell 10 %, which companies would be affected?"),
                ("money_ties", c.get("money"), f"Who lends to {nm} or guarantees its debts?"),
                ("roles_elsewhere", c.get("roles") and o["kind"] in ("person", "company", "listed"), f"Where else does {nm} hold board seats?")]
        out += [q for tool, ok, q in cand if ok and tool not in used]
    if len(ids) >= 2 and "connections" not in used:
        out.insert(0, f"How are {st.name(ids[0])} and {st.name(ids[1])} connected?")
    seen = []
    for q in out:
        if q not in seen:
            seen.append(q)
    return seen[:n]


# ---- the loop ------------------------------------------------------------------------------------------------------
class Session:
    def __init__(self, out: str | Path = "test4", profile: str = "none", provider: str | None = None,
                 model: str | None = None, llm=None, store: Store | None = None, session_id: str | None = None,
                 sessions_dir=...):
        """sessions_dir: where save() writes the conversation as JSON (default <out>/ask/sessions; None = not written:
        the web app keeps conversations in its database)."""
        self.st = store.fork() if store is not None else Store(out)
        self.profile = profile
        self.llm = llm if llm is not None else make_llm(profile, provider, model)
        self.id = session_id or time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]
        self.turns: list[dict] = []
        self.focus: str | None = None                  # company of the last answer (offline follow-ups: "its board")
        self.messages = [{"role": "system", "content": SYSTEM.format(date=self.st.data_date, today=time.strftime("%Y-%m-%d"))}]
        if sessions_dir is ...:
            sessions_dir = self.st.out / "ask" / "sessions"
        self.path = Path(sessions_dir) / f"{self.id}.json" if sessions_dir else None

    def _ids_in(self, res) -> list[str]:
        ids = []
        if isinstance(res, dict):
            for k in ("id", "top_id"):
                if isinstance(res.get(k), str):
                    ids.append(res[k])
        return ids

    def ask(self, question: str) -> dict:
        t0, calls, ids = time.time(), [], []
        if self.llm is None:                           # profile none: one routed tool, printed as text
            tool, args = route(self.st, question, self.focus)
            res = call(self.st, tool, args)
            calls.append({"tool": tool, "arguments": args, "result": res})
            ids += self._ids_in(res)
            answer = render(tool, res)
        else:
            for m in self.messages:                    # earlier tool results: shortened (they count against free quotas)
                if m["role"] == "tool" and len(m["content"]) > 600:
                    m["content"] = m["content"][:600] + " …(shortened; call the tool again if needed)"
            self.messages.append({"role": "user", "content": question})
            answer = ""
            for step in range(MAX_STEPS):
                if step < MAX_STEPS - 1:
                    r = self.llm.tool_chat(self.messages, TOOLS)
                else:                                  # last step: answer with what the tools gave so far
                    r = self.llm.tool_chat(self.messages + [{"role": "user", "content": "Answer now with what you have."}],
                                           TOOLS, tool_choice="none")
                self.messages.append(r["message"])
                if not r["tool_calls"]:
                    answer = r["content"]
                    break
                for c in r["tool_calls"]:
                    if c["name"] not in NAMES:
                        res = {"error": f"unknown tool {c['name']}; tools: {', '.join(NAMES)}"}
                    else:
                        try:
                            res = call(self.st, c["name"], c["arguments"], self.llm)
                        except Exception as e:                       # a bad argument must not end the conversation
                            res = {"error": f"{type(e).__name__}: {e}"}
                    calls.append({"tool": c["name"], "arguments": c["arguments"], "result": res})
                    ids += self._ids_in(res)
                    self.messages.append({"role": "tool", "tool_call_id": c["id"], "content": for_llm(res)})
        cited = sorted(cited_refs(answer), key=lambda r: (r[0], int(r[1:])))
        unknown = [r for r in cited if r not in self.st.refs]
        returned = {e for c in calls for e in re.findall(r'"ref": "([EDP]\d+)"', json.dumps(c["result"], default=str))}
        sources = [{"ref": r, **{k: v for k, v in self.st.refs[r].items() if k != "ref"}} for r in cited if r in self.st.refs]
        if self.llm is None:
            sources = [{"ref": r, **{k: v for k, v in self.st.refs[r].items() if k != "ref"}}
                       for r in sorted(returned, key=lambda r: (r[0], int(r[1:])))]
        used = {c["tool"] for t in self.turns for c in t["calls"]} | {c["tool"] for c in calls}
        used |= {{"roles": "roles_elsewhere", "money": "money_ties", "business": "business_ties"}.get(c["arguments"].get("kind"),
                  c["arguments"].get("kind")) for t in self.turns + [{"calls": calls}] for c in t["calls"] if c["tool"] == "ties"}
        uniq = list(dict.fromkeys(i for i in ids if i in self.st.nodes))
        if uniq:
            self.focus = uniq[0]
        turn = {"question": question, "answer": answer, "calls": calls, "sources": sources,
                "check": {"cited": cited, "not_from_tools": unknown + [r for r in cited if r not in returned and r not in unknown]},
                "suggestions": suggestions(self.st, uniq, used), "seconds": round(time.time() - t0, 1)}
        self.turns.append(turn)
        self.save()
        return turn

    @classmethod
    def load(cls, path: str | Path, out: str | Path = "test4", **kw) -> "Session":
        """A conversation saved as a JSON file, to go on with it."""
        return cls.restore(json.loads(Path(path).read_text(encoding="utf-8")), out, **kw)

    @classmethod
    def restore(cls, d: dict, out: str | Path = "test4", profile: str | None = None, llm=None,
                store: Store | None = None, **kw) -> "Session":
        """A saved conversation (to_dict()), to go on with it (after a restart of the web app): the questions and
        answers become the model's history again (tool results are not replayed: the model calls the tools again when
        needed), and the references the earlier answers cited keep their numbers, so new ones do not collide with them."""
        from ownership.engine.ask.report import evidence_items
        s = cls(out, profile or d.get("profile") or "none", llm=llm, store=store, session_id=d["id"], **kw)
        s.turns = d.get("turns", [])
        s.focus = d.get("focus")
        for t in s.turns:
            s.messages += [{"role": "user", "content": t["question"]}, {"role": "assistant", "content": t["answer"] or ""}]
            for r, item in sorted(evidence_items(t).items(), key=lambda x: (x[0][0], int(x[0][1:]))):
                s.st.refs.setdefault(r, item)
                s.st._ref_of.setdefault((r[0], item.get("doc"), item.get("date"), (item.get("quote") or "")[:80],
                                         item.get("about", "")), r)
        return s

    def to_dict(self) -> dict:
        return {"id": self.id, "profile": self.profile, "model": getattr(self.llm, "name", None),
                "data_date": self.st.data_date, "focus": self.focus, "turns": self.turns}

    def save(self):
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=1, default=str), encoding="utf-8")
