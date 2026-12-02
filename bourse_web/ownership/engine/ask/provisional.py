"""Reading a brand-new document on the spot: when a question touches a document the official runs have not read yet, the
question's own model reads it now, with the SAME instructions and the SAME checks as the Kaggle runs (ownership.collector.extract.schema /
ownership.collector.extract.run.check: every link must quote the text). The links come back marked PROVISIONAL (references P1, P2, ...):
shown in the answer and the session report, kept in a cache (`cache`: <out>/ask/provisional.jsonl by default, the web
app's database there), never written into the graph. The runs read the document later (JORT notices and report pages are
in the automatic cycle's queues); which documents they have read: read_ids().
"""
from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
from functools import lru_cache
from pathlib import Path

from ownership.collector.extract.run import TOOL, blocking, check, fold, labelled_ids, redact_personal
from ownership.collector.extract.schema import SCHEMA, guide_for, prompt_for

PHONE = re.compile(r"(?i)\b(t[ée]l(?:[ée]phone)?|fax|gsm|mobile|portable)[\s:.°n]*(?:\(?\+?216\)?\s*)?\d[\d\s./-]{6,}\d")
NUMBER8 = re.compile(r"(?<![\d,.])(?:\+?216[\s.-]?)?\d{2}[\s.]?\d{3}[\s.]?\d{3}(?![\d,.])|(?<![\d,.])\d{2}(?:[\s.]\d{2}){3}(?![\d,.])")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")


def redact_contacts(text: str) -> str:
    """Personal details of the project rules (ID numbers, birth dates, home addresses: ownership.collector.extract.run.redact_personal) +
    phone / fax numbers and e-mail addresses (contact persons named in notices)."""
    t = redact_personal(text or "")
    t = PHONE.sub(lambda m: m.group(1) + " : [numéro]", t)
    t = EMAIL.sub("[e-mail]", t)
    return re.sub(r"(?i)\b(t[ée]l|fax)\b[^\n\d]{0,12}(?:" + NUMBER8.pattern + ")", lambda m: m.group(1) + " : [numéro]", t)


OFFICIAL = {"Official Gazette (JORT) notice": "jort", "annual report / financial statements page": "reports"}


class JsonlCache:
    """Readings kept in <out>/ask/provisional.jsonl (key: document + model): the command-line assistant's cache."""

    def __init__(self, out: Path):
        self.path = Path(out) / "ask" / "provisional.jsonl"

    def get(self, doc_id: str, model: str) -> dict | None:
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                if r["doc_id"] == doc_id and r["model"] == model:
                    return r
        return None

    def put(self, rec: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


class MemoryCache:
    """Readings kept for the life of the process."""

    def __init__(self):
        self.rows, self.lock = {}, threading.Lock()

    def get(self, doc_id: str, model: str) -> dict | None:
        return self.rows.get((doc_id, model))

    def put(self, rec: dict) -> None:
        with self.lock:
            self.rows[(rec["doc_id"], rec["model"])] = rec


cache = None        # None = JsonlCache(<out>); the web app sets its database cache here (ownership.apps.ready)
_read_ids: dict = {}


def read_ids(out: Path) -> dict:
    """{"jort": notice ids, "reports": page ids} the graph's runs have read. From <out>/ask/read_ids.json when it exists
    (the web data folder: written by the export, reloaded when the file changes), else from the runs themselves."""
    p = Path(out) / "ask" / "read_ids.json"
    try:
        stamp = p.stat().st_mtime
    except OSError:
        return {t: _done(str(out), t) for t in ("jort", "reports")}
    hit = _read_ids.get(str(p))
    if not hit or hit[0] != stamp:
        d = json.loads(p.read_text(encoding="utf-8"))
        hit = _read_ids[str(p)] = (stamp, {k: frozenset(v) for k, v in d.items()})
    return hit[1]


@lru_cache(maxsize=4)
def _done(out: str, task: str) -> frozenset:
    """Ids answered by any run of a task (manual sessions + automatic cycles); JORT pieces "<id>#k" -> the notice id."""
    from ownership.collector.auto.tasks import TASKS
    ids = TASKS[task](Path(out), log=lambda *a: None).done_ids()
    return frozenset(d.split("#")[0] for d in ids) if task == "jort" else frozenset(ids)


def status(out: Path, doc_id: str, source: str) -> str:
    """in_graph | waiting (a kind of document the graph's runs read, this one not yet) | not_in_runs."""
    task = OFFICIAL.get(source)
    if not task:
        return "not_in_runs"
    key = doc_id.split("#")[0] if task == "jort" else doc_id
    return "in_graph" if key in read_ids(Path(out)).get(task, frozenset()) else "waiting"


def _doc(out: Path, doc_id: str) -> dict | None:
    db = Path(out) / "ask" / "docs.sqlite"
    if not db.exists():
        return None
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        r = con.execute("select doc_id, source, date, title, text, label, link from docs where doc_id = ?", [doc_id]).fetchone()
    finally:
        con.close()
    return dict(zip(("doc_id", "source", "date", "title", "text", "label", "link"), r)) if r else None


RETRY = """Your answer gave the links below, but their quotes are not written word for word in the text, so they cannot be
checked. Give them again, in the same JSON format, each with a quote copied EXACTLY from the text: one short passage or
one line as printed, character for character (a line that names the party and one that gives the figure are both fine).
Leave out a link that no passage of the text states.

LINKS:
"""


def _links(llm, n: dict, text: str, report: bool) -> list[dict]:
    """The model's links, checked. Links dropped ONLY because their quote is not word for word in the text (a paraphrase,
    often of figures printed on separate lines) are asked once more with the instruction to copy the passage exactly."""
    tf, ids = fold(text), labelled_ids(text)
    kw = dict(report=report, period=n.get("period"), topics=n.get("topics"))
    raw = [r for r in (llm.structured(guide_for(n), prompt_for(n, 9000), SCHEMA, TOOL).get("relations") or [])
           if isinstance(r, dict)]
    rels = [check(dict(r), tf, text, ids, **kw) for r in raw]
    again = [r for r, c in zip(raw, rels) if "quote_not_found" in c["flags"]
             and not any(blocking(f) for f in c["flags"] if f != "quote_not_found")]
    if again:
        res = llm.structured(guide_for(n), prompt_for(n, 9000) + "\n\n" + RETRY + json.dumps(again, ensure_ascii=False),
                             SCHEMA, TOOL)
        have = {(c["subject"], c["relation"], c["object"]) for c in rels if c.get("ok")}
        for r in res.get("relations") or []:
            c = check(dict(r), tf, text, ids, **kw) if isinstance(r, dict) else None
            if c and c.get("ok") and (c["subject"], c["relation"], c["object"]) not in have:
                c["flags"].append("quote_asked_again")
                rels.append(c)
                have.add((c["subject"], c["relation"], c["object"]))
    return rels


def _key(rels: list[dict], ok: bool) -> set:
    return {(r.get("subject"), r.get("relation"), r.get("object")) for r in rels if bool(r.get("ok")) == ok}


def read(st, ref: str, llm) -> dict:
    """Read the document behind a search reference (D3) or a document id; return its checked, provisional links."""
    item = st.refs.get(ref) or {}
    doc_id = item.get("doc_id") or ref
    d = _doc(st.out, doc_id)
    if not d:
        return {"error": f"unknown document {ref}: use a D reference returned by search_documents"}
    stt = status(st.out, d["doc_id"], d["source"])
    if stt == "in_graph":
        return {"document": d["label"], "status": "in_graph",
                "note": "already read for the graph: its links are in the graph (use ties / company_overview)"}
    model = getattr(llm, "name", "llm")
    c = cache if cache is not None else JsonlCache(st.out)
    rec = c.get(d["doc_id"], model)
    if rec is None:
        report = d["source"].startswith("annual report")
        n = {"id": d["doc_id"], "text": d["text"], "title": d["title"], "published": d["date"],
             "year": d["date"][:4], "ref": d["label"]}
        if report:                                   # a report page: the report instructions and checks
            n.update(source="bvmt_filing", period=d["date"], topics=re.findall(
                r"participations|consolidation|capital|related_parties|mandates", d["title"]))
        t0 = time.time()
        try:
            rels = _links(llm, n, d["text"], report)
        except Exception as e:
            return {"error": f"the model could not read the document now: {type(e).__name__}: {str(e)[:200]}"}
        keep = [{k: r.get(k) for k in ("subject", "relation", "object", "action", "role", "pct", "shares", "amount_tnd",
                                       "date", "counterparty", "on_behalf_of")} | {"quote": redact_contacts(r.get("quote") or "")}
                for r in rels if r.get("ok")]
        rec = {"doc_id": d["doc_id"], "model": model, "read_at": time.strftime("%Y-%m-%d %H:%M"),
               "seconds": round(time.time() - t0, 1), "source": d["source"], "document": d["label"], "date": d["date"],
               "links": keep, "dropped_by_checks": len(_key(rels, False) - _key(rels, True))}
        c.put(rec)
    rows = []
    for x in rec["links"]:
        ev = {"source": f"{rec['source']} — PROVISIONAL reading by {rec['model']} on {rec['read_at']}",
              "doc": rec["document"], "date": rec["date"], "quote": redact_contacts(x.get("quote") or "")[:300], "link": d["link"],
              "about": f"{x.get('subject')} {x.get('relation')} {x.get('object')}"}
        ev["ref"] = st.ref(ev, "P")
        rows.append({k: v for k, v in x.items() if k != "quote" and v not in (None, "")} | {"evidence": [ev]})
    return {"document": rec["document"], "date": rec["date"], "status": "provisional",
            "links": rows, "dropped_by_checks": rec["dropped_by_checks"],
            "note": ("PROVISIONAL: read just now, checked against the text, NOT in the graph yet"
                     + ("; it will be in the graph after the next data update" if stt == "waiting" else
                        "; this kind of document is not read for the graph"))}
