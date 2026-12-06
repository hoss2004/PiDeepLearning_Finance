"""Writes contagion/kaggle_llm_causes.ipynb (python -m ownership.engine.contagion.make_news_notebook). Edit the cells here, not in the .ipynb.

Second LLM pass: the cause of each price shock of the contagion study, read from the documents published around it
(contagion/news.py). Same install, servers and run loop as the JORT / report runs (extract/make_full_notebook.py), with:
  - queue = shock_queue.jsonl.gz / shock_queue_remaining_<date>.jsonl.gz, runner ownership.engine.contagion.news_run (answers in
    runs/part*/causes.jsonl);
  - the 30 hand-labelled shocks (contagion/gold/shock_sample.jsonl) first, scored against contagion/gold/shock_gold.jsonl;
    SMOKE = those 30 only;
  - gpt-oss:20b thinking low (short items, ~2,600 characters), no fallback; Output llm_causes.zip.
"""
from __future__ import annotations

import json
from pathlib import Path

from ownership.collector.extract.make_full_notebook import CELLS as FULL_CELLS

from ownership.collector.extract.make_full_notebook import PKG, embedded, source  # noqa: E402
EMBED = PKG + ["ownership/engine/contagion/__init__.py", "ownership/engine/contagion/news.py",
               "ownership/engine/contagion/news_run.py", "contagion/gold/shock_sample.jsonl", "contagion/gold/shock_gold.jsonl"]

INTRO = """# Price shocks → their cause (Kaggle, GPU T4 x2, Internet on)

Second LLM pass of the project. For each sharp move of a listed share found by the contagion study (2,829 shocks
2004-2026), the documents published about that company from 10 days before to 5 days after (exchange notices, CMF bulletin
pages, filings, ilboursa headlines, JORT notices, block trades / ex-dates) were put together on the project machine
(`python -m ownership.engine.contagion.news build`). The model names the cause (results, dividend, capital operation, ownership change,
governance, deal, distress, legal / regulatory, rating, trading, none), the document and a quote that must be in it, and
the direction of the news. Instructions: `CAUSE_GUIDE` in `contagion/news.py`.

**gpt-oss:20b, thinking low**, one Ollama server per T4 (as for the company reports).

**Input**: a dataset with `shock_queue.jsonl.gz` (1,702 shocks that have at least one document, newest first; 4.5 M
characters) or later the newest `shock_queue_remaining_<date>.jsonl.gz`.

**Run**: Settings → GPU **T4 x2**, Internet **on**. `SMOKE = True` first (only the 30 hand-labelled shocks, scored in cell
4b, ~5 min after the install), then `SMOKE = False` → *Save Version → Save & Run All (Commit)*. Expected: the whole queue in
one session (smoke 2026-11-15: 15 s per shock, 8 at a time → the queue in ~1-2 h). Output: `llm_causes.zip` (bring it back to `test4/contagion/news/kaggle/`)."""

GOLD_IDS = [json.loads(line)["id"] for line in source("contagion/gold/shock_sample.jsonl").read_text(encoding="utf-8").splitlines()] \
    if source("contagion/gold/shock_sample.jsonl").exists() else []
GOLD_ORDER = """
# the hand-labelled shocks first (they are queue items too); SMOKE = only them
gold_ids = """ + json.dumps(GOLD_IDS) + """
gold_set = set(gold_ids)
gold_items = [r for r in queue if r['id'] in gold_set]
print(f'hand-labelled shocks: {len(gold_items)} of {len(gold_ids)} in this queue file, {len(gold_set & done)} already done')
todo = [r for r in gold_items if r['id'] not in done] + ([] if SMOKE else [r for r in todo if r['id'] not in gold_set])
"""

SCORE = "## 4b. Score on the 30 hand-labelled shocks"
SCORE_CODE = """r = subprocess.run([sys.executable, '-m', 'ownership.engine.contagion.news', 'score', '--runs', 'runs'], capture_output=True, text=True)
print(r.stdout[-6000:], r.stderr[-2000:])
open('logs/shock_gold_score.txt', 'w').write(r.stdout)
pack()"""

SUMMARY = """recs = {}
for f in glob.glob('runs/part*/causes.jsonl'):
    for l in open(f, encoding='utf-8'):
        r = json.loads(l)
        if r['id'] not in recs or not r.get('error'):
            recs[r['id']] = r
ok = [r for r in recs.values() if not r.get('error')]
print(f'{len(ok):,} of {len(queue):,} shocks answered ({len(recs) - len(ok)} failed, retried next session)')
from collections import Counter
print(Counter(r['answer'].get('cause') for r in ok).most_common())
print(Counter((r.get('error') or '')[:60] for r in recs.values() if r.get('error')).most_common(5))
!ls -la {W}/llm_causes.zip"""


def build_cells():
    cells = []
    for kind, src in FULL_CELLS:
        if kind == "md" and src.startswith("# JORT notices"):
            src = INTRO
        if kind == "code" and "queue_part{k}.jsonl" in src and "jort_queue" in src:
            src = (src.replace("jort_queue_remaining_*", "shock_queue_remaining_*").replace("jort_queue.jsonl*", "shock_queue.jsonl*")
                   .replace("jort_queue.jsonl.gz / jort_queue_remaining_<date>.jsonl.gz", "shock_queue.jsonl.gz")
                   .replace("jort_queue_remaining_<date>.jsonl.gz", "shock_queue_remaining_<date>.jsonl.gz")
                   .replace("SMOKE = False                                # True: 8 items per part",
                            "SMOKE = False                                # True: only the 30 hand-labelled shocks (then scored); smoke 2026-11-15 done"))
            a = src.index("for k in (0, 1):\n    part = ")
            src = src[:a] + GOLD_ORDER.lstrip() + src[a:].replace("[: 8 if SMOKE else None]", "")
        if kind == "code" and "MODEL, THINK = 'gpt-oss:20b', 'medium'" in src:
            src = src.replace("MODEL, THINK = 'gpt-oss:20b', 'medium'",
                              "MODEL, THINK = 'gpt-oss:20b', 'low'          # short items: low (as for the company reports)")
            src = src.replace("FALLBACK_THINK = 'low'                       # an answer that hits the cap is asked again ONCE with this thinking level",
                              "FALLBACK_THINK = ''                          # no second try: failed items go to the next remaining queue")
            a = src.index("NUM_CTX, NUM_PREDICT = 16384, 9000")
            b = src.index("TIMEOUT = 1500")
            src = src[:a] + ("NUM_CTX, NUM_PREDICT = 8192, 3000            # items <= ~10k characters (~3.5k tokens); a JSON answer "
                             "of ~150 tokens + low reasoning\n") + src[b:]
        if kind == "code" and "'-m', 'ownership.collector.extract.run', '--notices'" in src:
            src = src.replace("'-m', 'ownership.collector.extract.run', '--notices'", "'-m', 'ownership.engine.contagion.news_run', '--items'")
        if kind == "code" and src.startswith("recs = {}"):
            src = SUMMARY
        if kind == "code":
            src = (src.replace("llm_full.zip", "llm_causes.zip").replace("relations.jsonl", "causes.jsonl")
                   .replace("for d in ('ownership/engine', 'ownership/collector/extract', 'runs', 'logs'):",
                            "for d in ('ownership/engine/contagion', 'ownership/collector/extract', 'contagion/gold', 'runs', 'logs'):"))
        if kind == "md":
            src = src.replace("llm_full.zip", "llm_causes.zip").replace("make_full_notebook", "make_news_notebook")
        cells.append((kind, src))
    cells += [("md", SCORE), ("code", SCORE_CODE)]
    out = []
    for kind, src in cells:
        if kind == "writefile":
            continue
        out.append((kind, src))
        if kind == "md" and src.startswith("## 0. Project files"):
            out += [("writefile", f) for f in embedded(EMBED)]
    return out


def main():
    nb = {"cells": [], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                    "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    for i, (kind, src) in enumerate(build_cells()):
        if kind == "writefile":
            body = source(src).read_text(encoding="utf-8")
            src = f"%%writefile /kaggle/working/{src}\n" + (body if body.strip() else "# (empty file)\n")
            kind = "code"
        c = {"cell_type": "markdown" if kind == "md" else "code", "id": f"c{i:02d}", "metadata": {},
             "source": src.splitlines(keepends=True)}
        if kind == "code":
            c.update({"execution_count": None, "outputs": []})
        nb["cells"].append(c)
    p = Path(__file__).with_name("kaggle_llm_causes.ipynb")
    p.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print("->", p, f"({p.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
