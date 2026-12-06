"""Session report: a saved conversation (<out>/ask/sessions/<id>.json) -> a PDF a person can keep or share.

    python -m ownership.engine.ask report [latest | <session id or path>] [--out test4]     -> <out>/ask/reports/<id>.pdf (+ .html)

Contents: cover (date, data date, model, the questions), then for each question the answer, its sources (every cited
reference with document, date and quote; links where the document is online), a warning when an answer cites a
reference no tool returned, the tools used; the follow-up suggestions; how to read the report. The answer text is the
model's Markdown, converted here (headings, lists, tables, bold / italic, quotes) and escaped first, so nothing in an
answer can inject HTML. Printed by headless Chromium (no other dependency). Holds person names (as the data): keep it
in the same hands as the data.
"""
from __future__ import annotations

import html
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

STATUS_NOTE = ("<b>now</b> = the tie is in force in the latest documents; <b>unknown</b> = seen in documents, no proof it "
               "ended (look at the date it was last seen); <b>ended</b> = a document shows it ended, or it stopped "
               "appearing in comparable documents.")


def _inline(s: str) -> str:
    s = re.sub(r"\\([*_`|#\\])", lambda m: f"&#{ord(m.group(1))};", s)   # Markdown escapes: \* -> a plain *
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", s)
    s = re.sub(r"(?<![\w_])_(?!\s)(.+?)(?<!\s)_(?![\w_])", r"<i>\1</i>", s)
    s = s.replace("&lt;br&gt;", "<br>").replace("&lt;br/&gt;", "<br>").replace("&lt;br /&gt;", "<br>")
    # references -> links to the source list of the same answer
    return re.sub(r"\b([EDP]\d+)\b", r'<a class="ref" href="#R-\1">\1</a>', s)


def md_to_html(text: str) -> str:
    """The subset of Markdown the models write. Input is escaped first."""
    lines = html.escape(text or "").replace("\r", "").split("\n")
    out, i = [], 0
    while i < len(lines):
        ln = lines[i]
        st = ln.strip()
        if not st:
            i += 1
            continue
        if st.startswith("|"):                                  # table
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(lines[i].strip())
                i += 1
            cells = [[c.strip() for c in r.strip("|").split("|")] for r in rows]
            body = [c for c in cells if not all(re.fullmatch(r":?-{2,}:?", x or "-") or not x for x in c)]
            if body:
                head, rest = body[0], body[1:]
                out.append("<table><thead><tr>" + "".join(f"<th>{_inline(c)}</th>" for c in head) + "</tr></thead><tbody>"
                           + "".join("<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in r) + "</tr>" for r in rest)
                           + "</tbody></table>")
            continue
        m = re.match(r"(#{1,4})\s+(.*)", st)
        if m:
            lvl = min(len(m.group(1)) + 2, 6)
            out.append(f"<h{lvl}>{_inline(m.group(2))}</h{lvl}>")
            i += 1
            continue
        if re.fullmatch(r"[-*_]{3,}", st):
            out.append("<hr>")
            i += 1
            continue
        if re.match(r"([-*•]|\d+[.)])\s+", st):                # list (nesting by indentation, one level)
            ordered = bool(re.match(r"\d+[.)]\s", st))
            items = []
            while i < len(lines) and re.match(r"\s*([-*•]|\d+[.)])\s+", lines[i]):
                lead = len(lines[i]) - len(lines[i].lstrip())
                item = re.sub(r"^\s*([-*•]|\d+[.)])\s+", "", lines[i])
                items.append((lead >= 2, item))
                i += 1
                while i < len(lines) and lines[i].startswith("    ") and not re.match(r"\s*([-*•]|\d+[.)])\s+", lines[i]):
                    items[-1] = (items[-1][0], items[-1][1] + " " + lines[i].strip())
                    i += 1
            tag = "ol" if ordered else "ul"
            h = f"<{tag}>"
            for sub, it in items:
                h += f'<li class="{"sub" if sub else ""}">{_inline(it)}</li>'
            out.append(h + f"</{tag}>")
            continue
        if st.startswith("&gt;"):
            q = []
            while i < len(lines) and lines[i].strip().startswith("&gt;"):
                q.append(lines[i].strip()[4:].strip())
                i += 1
            out.append("<blockquote>" + _inline(" ".join(q)) + "</blockquote>")
            continue
        para = [st]
        i += 1
        while i < len(lines) and lines[i].strip() and not re.match(r"\s*(\||#|>|&gt;|[-*•]\s|\d+[.)]\s)", lines[i]):
            para.append(lines[i].strip())
            i += 1
        out.append("<p>" + _inline(" ".join(para)) + "</p>")
    return "\n".join(out)


def plain_to_html(text: str) -> str:
    """Answers of the offline profile (text made by ownership.engine.ask.agent.render): kept as written, references linked."""
    return '<div class="plain">' + _inline(html.escape(text or "")) + "</div>"


def evidence_items(obj, found: dict | None = None) -> dict:
    """Every evidence item in saved tool results, by reference (graph records and document passages)."""
    found = {} if found is None else found
    if isinstance(obj, dict):
        r = obj.get("ref")
        if isinstance(r, str) and re.fullmatch(r"[EDP]\d+", r) and r not in found:
            if "matched_passage" in obj:
                found[r] = {"ref": r, "source": obj.get("source", ""), "doc": obj.get("document", ""),
                            "date": obj.get("date", ""), "quote": obj.get("matched_passage", "")[:400]}
            elif "doc" in obj or "source" in obj:
                found[r] = dict(obj)
        for v in obj.values():
            evidence_items(v, found)
    elif isinstance(obj, list):
        for v in obj:
            evidence_items(v, found)
    return found


def turn_sources(turn: dict, known: dict) -> tuple[list[dict], list[str]]:
    """Sources of one answer: the references it cites (read again from the text), else what its lookups returned."""
    from ownership.engine.ask.agent import cited_refs
    key = lambda r: (r[0], int(r[1:]))
    cited = sorted(cited_refs(turn.get("answer", "")), key=key)
    if cited:
        return [known[r] for r in cited if r in known], [r for r in cited if r not in known]
    own = evidence_items(turn.get("calls", []))
    return [own[r] for r in sorted(own, key=key)][:25], []


def _sources(srcs: list[dict], cited: bool) -> str:
    if not srcs:
        return '<p class="muted">No document references for this answer.</p>'
    title = "Sources" if cited else "Evidence returned by the lookups (the answer cites none)"
    h = f'<div class="sources"><h4>{title}</h4><ol class="src">'
    for s in srcs:
        link = s.get("link") or ""
        if link.startswith("http"):
            doc = f'<a href="{html.escape(link)}">{html.escape(s.get("doc") or link)}</a>'
        else:
            doc = html.escape(s.get("doc") or "")
        q = f'<div class="quote">“{html.escape(s["quote"])}”</div>' if s.get("quote") else ""
        about = f'<div class="about">{html.escape(s["about"])}</div>' if s.get("about") else ""
        h += (f'<li id="R-{s["ref"]}"><span class="rid">{s["ref"]}</span> <span class="srcname">{html.escape(s.get("source") or "")}'
              f'</span> · {doc} · <span class="date">{html.escape(s.get("date") or "")}</span>{about}{q}</li>')
    return h + "</ol></div>"


def _tools(turn: dict) -> str:
    bits = []
    for c in turn.get("calls", []):
        args = ", ".join(f"{k}={v}" for k, v in (c.get("arguments") or {}).items())
        bits.append(f"{c['tool']}({html.escape(args)})")
    return f'<p class="tools">Looked up: {"; ".join(bits)}</p>' if bits else ""


CSS = """
@page { size: A4; margin: 18mm 16mm 18mm 16mm; }
:root { --ink:#16181d; --muted:#5d6470; --line:#d9dce1; --accent:#1c5cab; --wash:#eef3fa; --warn:#fff4dc; --warnink:#6b4a00; }
* { box-sizing: border-box; }
body { font-family: "DejaVu Sans", "Liberation Sans", Arial, sans-serif; color: var(--ink); font-size: 10pt; line-height: 1.45; margin: 0; }
h1 { font-size: 20pt; margin: 0 0 4pt; }
h2 { font-size: 13pt; margin: 0 0 6pt; color: var(--accent); }
h3, h4, h5, h6 { margin: 10pt 0 4pt; }
h4 { font-size: 10.5pt; } h5, h6 { font-size: 10pt; }
.cover { border-bottom: 2px solid var(--accent); padding-bottom: 10pt; margin-bottom: 14pt; }
.meta { color: var(--muted); font-size: 9pt; }
.meta td { padding: 1pt 10pt 1pt 0; border: 0; }
.toc ol { margin: 6pt 0 0 16pt; padding: 0; }
.toc li { margin: 2pt 0; }
.turn { margin: 16pt 0 0; padding-top: 10pt; border-top: 1px solid var(--line); }
.q { background: var(--wash); border-left: 4px solid var(--accent); padding: 6pt 10pt; font-weight: 600; margin: 0 0 8pt; }
.answer p { margin: 4pt 0 6pt; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0 8pt; font-size: 8.8pt; break-inside: auto; }
tr { break-inside: avoid; }
th { background: #f3f4f6; text-align: left; font-weight: 600; }
th, td { border: 1px solid var(--line); padding: 3pt 5pt; vertical-align: top; }
ul, ol { margin: 4pt 0 6pt 16pt; padding: 0; }
li.sub { margin-left: 14pt; }
blockquote { margin: 6pt 0; padding: 4pt 10pt; border-left: 3px solid var(--line); color: #333; font-style: italic; }
code { font-size: 8.5pt; background: #f3f4f6; padding: 0 2pt; }
a { color: var(--accent); text-decoration: none; }
a.ref { font-size: 8pt; font-weight: 600; }
.plain { white-space: pre-wrap; font-family: "DejaVu Sans Mono", monospace; font-size: 8.5pt; }
.sources { margin-top: 8pt; }
.sources h4 { font-size: 9.5pt; color: var(--muted); margin: 6pt 0 2pt; }
ol.src { list-style: none; margin: 0; padding: 0; font-size: 8.3pt; }
ol.src li { padding: 3pt 0; border-bottom: 1px dotted var(--line); break-inside: avoid; }
.rid { display: inline-block; min-width: 26pt; font-weight: 700; color: var(--accent); }
.srcname { color: var(--muted); }
.date { color: var(--muted); }
.quote { margin: 2pt 0 0 28pt; color: #333; font-style: italic; }
.about { margin: 1pt 0 0 28pt; color: var(--muted); }
.tools { color: var(--muted); font-size: 7.8pt; margin-top: 6pt; }
.warn { background: var(--warn); color: var(--warnink); padding: 5pt 8pt; border-radius: 4pt; font-size: 9pt; margin: 6pt 0; }
.box { border: 1px solid var(--line); border-radius: 5pt; padding: 8pt 10pt; margin-top: 16pt; font-size: 9pt; break-inside: avoid; }
.muted { color: var(--muted); }
"""


def to_html(sess: dict) -> str:
    turns = sess.get("turns", [])
    started = sess["id"][:8]
    when = f"{started[:4]}-{started[4:6]}-{started[6:8]}"
    model = sess.get("model") or "none (offline: questions answered by rules, no AI model)"
    h = [f"<!doctype html><html lang='en'><head><meta charset='utf-8'><title>Session {html.escape(sess['id'])}</title>"
         f"<style>{CSS}</style></head><body>"]
    h.append(f"<div class='cover'><h1>Questions about Tunisian companies</h1>"
             f"<table class='meta'><tr><td>Session</td><td>{html.escape(sess['id'])} ({when})</td></tr>"
             f"<tr><td>Data as of</td><td>{html.escape(sess.get('data_date') or '')}</td></tr>"
             f"<tr><td>Answered by</td><td>{html.escape(model)} (profile {html.escape(sess.get('profile') or '')})</td></tr>"
             f"<tr><td>Questions</td><td>{len(turns)}</td></tr></table>"
             "<div class='toc'><ol>" + "".join(f"<li><a href='#Q{k + 1}'>{html.escape(t['question'])}</a></li>"
                                               for k, t in enumerate(turns)) + "</ol></div></div>")
    known: dict = {}
    for k, t in enumerate(turns):
        evidence_items(t.get("calls", []), known)        # a later answer may cite what an earlier lookup returned
        offline = not sess.get("model")
        ans = plain_to_html(t["answer"]) if offline else md_to_html(t["answer"])
        h.append(f"<div class='turn' id='Q{k + 1}'><h2>Question {k + 1}</h2><div class='q'>{html.escape(t['question'])}</div>"
                 f"<div class='answer'>{ans}</div>")
        srcs, bad = turn_sources(t, known)
        if bad:
            h.append(f"<div class='warn'>Check: the answer cites {', '.join(bad)}, which no data lookup returned. "
                     "Treat the statements carrying these references with care.</div>")
        from ownership.engine.ask.agent import cited_refs
        h.append(_sources(srcs, bool(cited_refs(t.get("answer", "")))))
        h.append(_tools(t) + "</div>")
    last = turns[-1]["suggestions"] if turns else []
    if last:
        h.append("<div class='box'><b>Questions you could ask next</b><ul>" +
                 "".join(f"<li>{html.escape(q)}</li>" for q in last) + "</ul></div>")
    h.append("<div class='box'><b>How to read this report</b><ul>"
             "<li>Every fact in an answer carries references (E… = a record of the company graph, D… = a passage of a "
             "document, P… = a PROVISIONAL link read on the spot from a document the graph has not read yet). The sources under each answer give the document, its date and the quoted words.</li>"
             f"<li>Statuses: {STATUS_NOTE}</li>"
             "<li>Sources marked <i>read by AI</i> were extracted from the document by a language model and checked "
             "automatically against the document's text; hand checks found most of them right, but not all.</li>"
             "<li>Percentages of capital come from different documents and dates; they can overlap (a group and the "
             "companies inside it) and need not add up to 100 %.</li>"
             "<li>Contagion forecasts are average effects measured on past price shocks (2004-2026): right on average, "
             "uncertain for one company.</li>"
             f"<li>Only documents collected up to {html.escape(sess.get('data_date') or '')} are used. Persons appear by "
             "name only.</li></ul></div>")
    h.append("</body></html>")
    return "\n".join(h)


BROWSERS = ("chromium", "chromium-browser", "google-chrome", "google-chrome-stable", "chrome", "msedge", "microsoft-edge")
BROWSER_PATHS = (                       # usual install places when the browser is not on PATH (Windows, macOS)
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
)


def chromium() -> str:
    """The browser that prints the PDF: OWNERSHIP_BROWSER (environment / .env) if set, else Chromium, Chrome or Edge."""
    own = os.environ.get("OWNERSHIP_BROWSER")
    if own:
        return own
    for b in BROWSERS:
        p = shutil.which(b)
        if p:
            return p
    for p in BROWSER_PATHS:
        if Path(p).exists():
            return p
    raise RuntimeError("no Chrome, Chromium or Edge found to print the PDF (set OWNERSHIP_BROWSER in .env)")


def pdf_bytes(sess: dict) -> bytes:
    """A conversation (Session.to_dict()) -> PDF bytes (headless Chromium, in a temporary folder)."""
    with tempfile.TemporaryDirectory() as d:
        hp, pdf = Path(d) / "report.html", Path(d) / "report.pdf"
        hp.write_text(to_html(sess), encoding="utf-8")
        r = subprocess.run([chromium(), "--headless", "--disable-gpu", "--no-pdf-header-footer",
                            f"--user-data-dir={Path(d) / 'profile'}", f"--print-to-pdf={pdf}", hp.as_uri()],
                           capture_output=True, text=True, timeout=180)
        if not pdf.exists():
            raise RuntimeError(f"Chromium did not write the PDF: {r.stderr[-500:]}")
        return pdf.read_bytes()



def build(session: str | Path, out: str | Path = "test4") -> Path:
    out = Path(out)
    sd = out / "ask" / "sessions"
    if str(session) == "latest":
        files = sorted(sd.glob("*.json"))
        if not files:
            raise SystemExit(f"no saved session in {sd}")
        session = files[-1]
    p = Path(session)
    if not p.exists():
        p = sd / f"{session}.json"
    sess = json.loads(p.read_text(encoding="utf-8"))
    dest = out / "ask" / "reports"
    dest.mkdir(parents=True, exist_ok=True)
    hp, pdf = dest / f"{sess['id']}.html", dest / f"{sess['id']}.pdf"
    hp.write_text(to_html(sess), encoding="utf-8")
    with tempfile.TemporaryDirectory() as prof:
        r = subprocess.run([chromium(), "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--user-data-dir={prof}",
                            f"--print-to-pdf={pdf.resolve()}", hp.resolve().as_uri()], capture_output=True, text=True,
                           timeout=180)
    if not pdf.exists():
        raise SystemExit(f"Chromium did not write the PDF: {r.stderr[-500:]}")
    return pdf
