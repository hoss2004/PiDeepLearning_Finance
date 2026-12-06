"""LLM run over the shock queue (contagion/news.py): one answer per shock = cause, document, quote, news direction.

    python -m ownership.engine.contagion.news_run --items queue_part0.jsonl --out runs/part0 --workers 4 [--max-minutes 600]
        -> runs/part0/causes.jsonl  ({id, model, seconds, error, answer}); resumable (finished ids skipped)
Model / server from the environment like ownership.collector.extract.run (ownership.engine.llm.get_llm: LLM_PROVIDER, LLM_MODEL, LLM_BASE_URL, ...).
The checks (document cited exists, quote in it) are applied on import (python -m ownership.engine.contagion.news import).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ownership.engine.contagion.news import CAUSE_GUIDE, CAUSE_SCHEMA, CAUSE_TOOL


def prompt(item: dict) -> str:
    return item["text"] + "\n\nWhat caused this move? Answer with the JSON object."


def run(llm, items: list[dict], out: Path, workers: int = 1, max_minutes: float = 0) -> None:
    out.mkdir(parents=True, exist_ok=True)
    dest = out / "causes.jsonl"
    done = set()
    if dest.exists():
        for line in dest.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not r.get("error"):
                done.add(r["id"])
    todo = [x for x in items if x["id"] not in done]
    print(f"{getattr(llm, 'name', 'llm')}: {len(todo)} shocks to do ({len(done)} done)", flush=True)
    deadline = time.time() + max_minutes * 60 if max_minutes else None

    def one(x):
        t0 = time.time()
        if deadline and t0 > deadline:
            return None
        try:
            ans = llm.structured(CAUSE_GUIDE, prompt(x), CAUSE_SCHEMA, CAUSE_TOOL)
            if not isinstance(ans, dict) or "cause" not in ans:
                raise ValueError("no 'cause' in the answer")
            return {"id": x["id"], "model": getattr(llm, "name", "llm"), "seconds": round(time.time() - t0, 2),
                    "error": None, "answer": ans}
        except Exception as e:
            return {"id": x["id"], "model": getattr(llm, "name", "llm"), "seconds": round(time.time() - t0, 2),
                    "error": f"{type(e).__name__}: {str(e)[:300]}", "answer": None}

    ok = err = 0
    with open(dest, "a", encoding="utf-8") as fh, ThreadPoolExecutor(max_workers=workers) as ex:
        for rec in ex.map(one, todo):
            if rec is None:
                continue
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            ok += not rec["error"]
            err += bool(rec["error"])
    print(f"done: {ok} ok, {err} errors -> {dest}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("LLM_CONCURRENCY", 1)))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-minutes", type=float, default=0)
    a = ap.parse_args()
    import gzip
    op = gzip.open if a.items.endswith(".gz") else open
    items = [json.loads(line) for line in op(a.items, "rt", encoding="utf-8") if line.strip()]
    if a.limit:
        items = items[:a.limit]
    from ownership.engine.llm import get_llm
    run(get_llm(), items, Path(a.out), a.workers, a.max_minutes)


if __name__ == "__main__":
    main()
