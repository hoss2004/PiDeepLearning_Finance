"""Automatic LLM runs on Kaggle for new documents: no manual upload, run or download.

    python -m ownership.collector.auto run    [--out test4] [--tasks jort,reports,causes] [--dry-run]   one full cycle (or continue one)
    python -m ownership.collector.auto plan   [--out test4] [--tasks ...]                                 only count the new items (nothing sent)
    python -m ownership.collector.auto status [--out test4]                                               where the current cycle is

A cycle: rebuild each queue from today's data and keep the items never read -> upload them as a new version of the private
dataset <user>/bourse-auto-queues -> start each notebook (<user>/bourse-auto-jort, -reports, -causes; GPU T4 x2, internet
on, private) -> wait (checks every 5 min, up to 12.5 h) -> download its result zip next to the manual sessions' zips ->
import with all checks -> rebuild graph, dated links, viewers, guide and search index. Tasks with nothing new are skipped.

Needs in the project's .env:  KAGGLE_USERNAME=<name>  and  KAGGLE_API_TOKEN=<token from kaggle.com/settings -> API>.
The weekly job (weekly_update.sh) runs it at the end when these are set.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

WEB = Path(__file__).resolve().parents[3]          # the web project: its .env (keys), after the current folder's


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "plan", "status"])
    ap.add_argument("--out", default="test4")
    ap.add_argument("--tasks", default="jort,reports,causes")
    ap.add_argument("--dry-run", action="store_true", help="plan and show what would be sent, send nothing")
    ap.add_argument("--hours", type=float, default=12.5, help="how long to wait for one notebook")
    ap.add_argument("--poll-minutes", type=float, default=5)
    a = ap.parse_args()
    from ownership.engine.ask.agent import load_env
    load_env(Path.cwd())
    load_env(WEB)
    from ownership.collector.auto.cycle import Cycle
    names = [t.strip() for t in a.tasks.split(",") if t.strip()]
    if a.cmd == "status":
        p = Path(a.out) / "auto" / "state.json"
        print(p.read_text() if p.exists() else "no cycle yet")
        return
    c = Cycle(a.out, names, dry_run=a.dry_run or a.cmd == "plan", hours=a.hours, poll_minutes=a.poll_minutes)
    if a.cmd == "plan":
        c.plan()
        print(json.dumps(c.state, indent=1))
        c.state_p.unlink(missing_ok=True)            # only a count: no cycle is opened
        return
    st = c.run()
    bad = [n for n, s in st.get("tasks", {}).items() if s["stage"] in ("error", "no_output", "plan_failed")]
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
