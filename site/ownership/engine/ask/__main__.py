"""Ask questions about the companies, in plain language (French or English, typos fine).

    python -m ownership.engine.ask index [--out test4]                      build the document search index (once, ~30 s; again after updates)
    python -m ownership.engine.ask chat  [--profile none|cloud|gpu]        conversation in the terminal
    python -m ownership.engine.ask ask "who owns BIAT?" [--profile ...]    one question
    python -m ownership.engine.ask tool ties '{"company": "BIAT", "kind": "owners"}'   run one tool directly (testing)
    python -m ownership.engine.ask report [latest | <session id>]           PDF of a saved conversation -> <out>/ask/reports/<id>.pdf

Profiles: none = no LLM (simple questions routed to the tools by key words); cloud = free online API (put e.g.
GROQ_API_KEY=... in the file .env of the project folder; --provider groq|openrouter|gemini); gpu = Ollama on this
machine (gpt-oss:20b). In the chat: /report (PDF of the conversation so far), /tools, /tool <name> <json>, /new
(forget the conversation), /quit.
Sessions are saved in <out>/ask/sessions/.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

WEB = Path(__file__).resolve().parents[3]          # the web project: its .env (keys), after the current folder's


def show(turn: dict):
    print("\n" + (turn["answer"] or "(no answer)"))
    if turn["sources"] and any(s for s in turn["sources"]):
        print("\nSources:")
        for s in turn["sources"][:20]:
            q = f' — “{s["quote"][:160]}”' if s.get("quote") else ""
            print(f"  [{s['ref']}] {s.get('source', '')}: {s.get('doc', '')} ({s.get('date', '')}){q}")
    bad = turn["check"]["not_from_tools"]
    if bad:
        print(f"\n⚠ cited but not returned by any tool: {', '.join(bad)} — treat those statements with care")
    if turn["suggestions"]:
        print("\nYou could also ask:")
        for q in turn["suggestions"]:
            print("  • " + q)
    print(f"\n({turn['seconds']} s, {len(turn['calls'])} tool call(s))")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["index", "chat", "ask", "tool", "report"])
    ap.add_argument("rest", nargs="*")
    ap.add_argument("--out", default="test4")
    ap.add_argument("--profile", default="none", choices=["none", "cloud", "gpu"])
    ap.add_argument("--provider", help="cloud: groq (default) | openrouter | gemini")
    ap.add_argument("--model")
    ap.add_argument("--pdf", action="store_true", help="ask: also make the PDF report")
    a = ap.parse_args()
    out = Path(a.out)
    from ownership.engine.ask.agent import Session, load_env
    load_env(Path.cwd())
    load_env(WEB)
    if a.cmd == "index":
        from ownership.engine.ask.index import build
        from ownership.engine.ask.store import Store
        build(out)
        Store(out).aliases                              # writes <out>/ask/aliases.json
        return
    if a.cmd == "report":
        from ownership.engine.ask.report import build
        print(f"-> {build(a.rest[0] if a.rest else 'latest', out)}")
        return
    if a.cmd == "tool":
        from ownership.engine.ask.store import Store
        from ownership.engine.ask.tools import call
        print(json.dumps(call(Store(out), a.rest[0], json.loads(a.rest[1]) if len(a.rest) > 1 else {}),
                         ensure_ascii=False, indent=1, default=str))
        return
    if not (out / "ask" / "docs.sqlite").exists():
        sys.exit(f"no search index yet: run  python -m ownership.engine.ask index --out {out}")
    s = Session(out, a.profile, a.provider, a.model)
    if a.cmd == "ask":
        show(s.ask(" ".join(a.rest)))
        print(f"(session saved: {s.path})")
        if a.pdf:
            from ownership.engine.ask.report import build
            print(f"-> {build(s.path, out)}")
        return
    print(f"Ask about Tunisian companies (data of {s.st.data_date}, profile {a.profile}"
          f"{', model ' + s.llm.name if s.llm else ''}). /quit to leave.")
    while True:
        try:
            q = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            continue
        if q in ("/quit", "/exit", "/q"):
            break
        if q == "/tools":
            from ownership.engine.ask.tools import TOOLS
            for t in TOOLS:
                print(f"  {t['function']['name']}: {t['function']['description'][:110]}")
            continue
        if q.startswith("/tool "):
            from ownership.engine.ask.tools import call
            name, _, js = q[6:].partition(" ")
            print(json.dumps(call(s.st, name, json.loads(js or "{}")), ensure_ascii=False, indent=1, default=str)[:6000])
            continue
        if q == "/report":
            if not s.turns:
                print("(nothing asked yet)")
                continue
            from ownership.engine.ask.report import build
            print(f"-> {build(s.path, out)}")
            continue
        if q == "/new":
            s = Session(out, a.profile, a.provider, a.model)
            print("(new conversation)")
            continue
        try:
            show(s.ask(q))
        except Exception as e:                          # network / quota errors: say it, keep the conversation
            print(f"error: {type(e).__name__}: {e}")
    print(f"(session saved: {s.path}; PDF: python -m ownership.engine.ask report {s.id})")


if __name__ == "__main__":
    main()
