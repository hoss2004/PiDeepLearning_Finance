"""Writes extract/kaggle_llm_reports.ipynb (python -m ownership.collector.extract.make_reports_notebook). Edit the cells here, not in the .ipynb.

Company reports (financial statement notes, auditors' special reports, management / post-AGM reports) -> links, with the
model and servers of the JORT run (extract/make_full_notebook.py: same install, servers, run loop). Differences:
  - queue = report_queue.jsonl.gz / report_queue_remaining_<date>.jsonl.gz (python -m ownership.collector.extract.build_report_queue; the
    items carry source cmf_statement / bvmt_filing -> ownership.collector.extract.run uses REPORT_GUIDE and report_prompt);
  - the 21 hand-labelled gold items (extract/gold/report_sample.jsonl) are read FIRST; SMOKE = those 21 only, then scored
    against extract/gold/report_gold.jsonl (cell 4) before the long run is started;
  - Output: llm_reports.zip.
"""
from __future__ import annotations

import json
from pathlib import Path

from ownership.collector.extract.make_full_notebook import CELLS as FULL_CELLS
from ownership.collector.extract.make_full_notebook import PKG, embedded, source

EMBED = PKG + ["ownership/collector/extract/evaluate.py", "extract/gold/report_sample.jsonl", "extract/gold/report_gold.jsonl"]

INTRO = """# Company reports → company links (Kaggle, GPU T4 x2, Internet on)

**gpt-oss:20b, thinking LOW**, one Ollama server per T4. Chosen from two test runs on the 21 hand-labelled pages
(2026-11-13): low F1 0.76 (precision 0.93, recall 0.65), ~220 pages / hour; medium 0.64-0.77 from one run to the next
and 4x slower. Instructions: `REPORT_GUIDE` in `extract/schema.py` (holdings tables, consolidation scope, shareholder
structure, related-party agreements, board lists and directors' other mandates; no amounts paid to persons). Every link
carries a quote that must be in the text.

**Input**: a dataset with `report_queue.jsonl.gz` (5,333 pages of annual / consolidated statements, management and post-AGM
reports; ownership pages first, newest first) or, from the 2nd session on, the newest `report_queue_remaining_<date>.jsonl.gz`.

**Run**: Settings → GPU **T4 x2**, Internet **on** → *Save Version → Save & Run All (Commit)*. The 21 hand-labelled pages
are read first and scored (cell 4b), then the queue for `HOURS`. Output: `llm_reports.zip` (bring it back to the project:
`test4/llm_reports/kaggle/`). Whole queue ≈ 24 h ≈ 2-3 sessions. `SMOKE = True` = the 21 pages only."""

GOLD_IDS = [json.loads(line)["id"] for line in source("extract/gold/report_sample.jsonl").read_text(encoding="utf-8").splitlines()] \
    if source("extract/gold/report_sample.jsonl").exists() else []
GOLD_ORDER = """
# the hand-labelled pages first (they are queue items too); SMOKE = only them
gold_ids = """ + json.dumps(GOLD_IDS, ensure_ascii=False) + """
gold_set = set(gold_ids)
gold_items = [r for r in queue if r['id'] in gold_set]
print(f'hand-labelled pages: {len(gold_items)} of {len(gold_ids)} in this queue file, '
      f'{len(gold_set & done)} already done in earlier output')
todo = [r for r in gold_items if r['id'] not in done] + ([] if SMOKE else [r for r in todo if r['id'] not in gold_set])
"""

SCORE = """## 4b. Score of the hand-labelled pages (21 items, 228 links)"""
SCORE_CODE = """import subprocess, sys, glob
from pathlib import Path

def score(runs='runs', tag=''):
    gold_rel = Path(f'gold_relations{tag}.jsonl')
    with open(gold_rel, 'w', encoding='utf-8') as fh:
        for f in glob.glob(f'{runs}/part*/relations.jsonl'):
            for l in open(f, encoding='utf-8'):
                if json.loads(l)['id'] in gold_set:
                    fh.write(l)
    r = subprocess.run([sys.executable, '-m', 'ownership.collector.extract.evaluate', '--gold', 'extract/gold/report_gold.jsonl', '--pred',
                        str(gold_rel), '--errors', f'logs/report_gold_errors{tag}.csv'], capture_output=True, text=True)
    print(r.stdout[-6000:], r.stderr[-2000:])
    open(f'logs/report_gold_score{tag}.txt', 'w').write(r.stdout)

score()
pack()"""

LOW = """## 4c. SMOKE only: the same pages again with thinking LOW (speed / quality comparison; ~10-15 min)
On the JORT notices thinking low was 4x faster but missed links (F1 0.70 vs 0.90). Report pages are mostly tables: this
measures whether low is good enough here. Results in `runs_low/`, score in `logs/report_gold_score_low.txt`."""
LOW_CODE = """COMPARE_LOW = False                          # smoke 2 done (2026-11-13): low chosen
if SMOKE and COMPARE_LOW:
    t1 = time.time(); procs = []
    for k in (0, 1):
        port = SERVERS[k % len(SERVERS)][1]
        e = dict(os.environ, LLM_PROVIDER='ollama', LLM_MODEL=MODEL, LLM_BASE_URL=f'http://127.0.0.1:{port}',
                 LLM_NUM_CTX=str(NUM_CTX), LLM_NUM_PREDICT=str(NUM_PREDICT), LLM_EXTRA_BODY=json.dumps({'think': 'low'}),
                 LLM_TIMEOUT=str(TIMEOUT), LLM_FALLBACK_EXTRA_BODY='', LLM_CACHE=f'/tmp/llm_cache_low_part{k}')
        workers = PAR if MODE == 'per_gpu' else PAR // 2
        cmd = [sys.executable, '-m', 'ownership.collector.extract.run', '--notices', f'queue_part{k}.jsonl', '--out', f'runs_low/part{k}',
               '--workers', str(workers), '--max-minutes', '60']
        procs.append(subprocess.Popen(cmd, stdout=open(W / 'logs' / f'run_low_part{k}.log', 'a'), stderr=subprocess.STDOUT, env=e))
    for p_ in procs:
        p_.wait()
    open('runs_low/_wall.txt', 'w').write(f'{time.time() - t1:.0f}')
    print(f'thinking low: {time.time() - t1:.0f} s wall clock for {len(gold_items)} pages')
    score('runs_low', '_low')
    subprocess.run('rm -f llm_reports.zip && zip -qr llm_reports.zip runs runs_low logs', shell=True, cwd=W)"""


def build_cells():
    cells = []
    for kind, src in FULL_CELLS:
        if kind == "md" and src.startswith("# JORT notices"):
            src = INTRO
        if kind == "code" and "queue_part{k}.jsonl" in src and "jort_queue" in src:
            src = (src.replace("llm_full.zip", "llm_reports.zip")
                   .replace("jort_queue_remaining_*", "report_queue_remaining_*").replace("jort_queue.jsonl*", "report_queue.jsonl*")
                   .replace("jort_queue.jsonl.gz / jort_queue_remaining_<date>.jsonl.gz", "report_queue.jsonl.gz")
                   .replace("jort_queue_remaining_<date>.jsonl.gz", "report_queue_remaining_<date>.jsonl.gz")
                   .replace("SMOKE = False                                # True: 8 items per part",
                            "SMOKE = False                                # True: only the 21 hand-labelled pages (then scored)"))
            a = src.index("for k in (0, 1):\n    part = ")
            src = src[:a] + GOLD_ORDER.lstrip() + src[a:].replace("[: 8 if SMOKE else None]", "")
        if kind == "code" and "MODEL, THINK = 'gpt-oss:20b', 'medium'" in src:
            # SMOKE 1 / 2 (2026-11-13) on the 21 report gold pages: think low F1 0.76 (P 0.93, R 0.65), 222 pages / h;
            # medium 0.64-0.77 from one run to the next, ~50 pages / h, 4-6 of 21 answers hit the output cap
            src = src.replace("MODEL, THINK = 'gpt-oss:20b', 'medium'",
                              "MODEL, THINK = 'gpt-oss:20b', 'low'          # reports: low (smoke 2: F1 0.76 vs medium 0.64, 4x faster)")
            src = src.replace("FALLBACK_THINK = 'low'                       # an answer that hits the cap is asked again ONCE with this thinking level",
                              "FALLBACK_THINK = ''                          # no second try: failed items go to the next remaining queue")
            src = src.replace("SMOKE = True                                 # True: only the 21 hand-labelled pages (then scored)",
                              "SMOKE = False                                # True: only the 21 hand-labelled pages (then scored)")
        if kind == "code":
            src = src.replace("llm_full.zip", "llm_reports.zip").replace(
                "for d in ('ownership/engine', 'ownership/collector/extract', 'runs', 'logs'):",
                "for d in ('ownership/engine', 'ownership/collector/extract', 'extract/gold', 'runs', 'logs'):")
        if kind == "md":
            src = src.replace("llm_full.zip", "llm_reports.zip").replace("make_full_notebook", "make_reports_notebook")
        cells.append((kind, src))
    cells += [("md", SCORE), ("code", SCORE_CODE), ("md", LOW), ("code", LOW_CODE)]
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
    p = Path(__file__).with_name("kaggle_llm_reports.ipynb")
    p.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print("->", p, f"({p.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
