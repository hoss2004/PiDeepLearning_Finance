"""Writes extract/kaggle_llm_jort_full.ipynb (python -m ownership.collector.extract.make_full_notebook). Edit the cells here, not in the .ipynb.

The full LLM run over the JORT notices about BVMT-related companies with the model chosen in round 2 (2026-11-08:
gpt-oss:20b, thinking medium: F1 0.90, precision 0.92, recall 0.89 on the 60 hand-labelled notices). Input: the work list
of `python -m ownership.collector.extract.build_queue` (test4/llm_full/jort_queue.jsonl.gz) uploaded as a small private Kaggle dataset. The code
is embedded (%%writefile). Resumable over sessions: the previous Output added as input is unpacked and its notices skipped."""
from __future__ import annotations

import json
import os
from pathlib import Path

from ownership.collector.extract.make_notebook import CELLS as COMPARE_CELLS

WEB = Path(__file__).resolve().parents[3]                         # the web project: code embedded from its ownership/ app
DEV = Path(os.environ.get("OWNERSHIP_DEV_DIR") or ".").resolve()  # development folder: the hand-labelled answer keys (gold)
PKG = ["ownership/__init__.py", "ownership/engine/__init__.py", "ownership/engine/llm.py", "ownership/collector/__init__.py",
       "ownership/collector/extract/__init__.py", "ownership/collector/extract/schema.py", "ownership/collector/extract/run.py"]
DIRS = "'ownership/engine', 'ownership/collector/extract'"           # package folders made on Kaggle before the files


def source(p: str) -> Path:
    """Where an embedded file is read here: code from the app, answer keys from the development folder."""
    return WEB / p if p.startswith("ownership/") else DEV / p


def embedded(files: list[str]) -> list[str]:
    """The files that exist here (a server has no answer keys: the notebook then runs without its scoring cells)."""
    return [f for f in files if source(f).exists()]


EMBED = PKG
INSTALL = next(src for kind, src in COMPARE_CELLS if kind == "code" and "def install_ollama" in src)
INSTALL = INSTALL[:INSTALL.index("env = dict(os.environ")]          # install only; the servers are started below

CELLS = [
    ("md", """# JORT notices → company links, full run (Kaggle, GPU T4 x2, Internet on)

Model: **gpt-oss:20b, thinking medium** (round 2 on 60 hand-labelled notices: F1 0.90, precision 0.92, recall 0.89; registry
ids right on 97 % of matched links after the deterministic id check). Same instructions, schema and checks as the comparison
notebook (`extract/schema.py`, `extract/run.py`): every link carries a quote that must be in the text.

**Input**: the dataset with `jort_queue.jsonl.gz` (made by `python -m ownership.collector.extract.build_queue`: 11,932 items = notices about the
companies of the BVMT data, long notices in pieces, dormant-account lists and balance sheets left out, most useful first).

**Run**: Settings → GPU **T4 x2**, Internet **on**. `SMOKE = True` once (8 items per GPU, checks install + speed), then
`SMOKE = False` → *Save Version → Save & Run All (Commit)*. One session reads for `HOURS` (Kaggle stops at 12 h); the
Output tab has `llm_full.zip` (`runs/part0|1/relations.jsonl` + logs), rebuilt every 15 min.

**Next sessions**: upload the newest `jort_queue_remaining_<date>.jsonl.gz` (made in the project after each session: only the
items not done yet) as a NEW VERSION of the queue dataset (or add it next to the old file: the notebook takes the newest
`jort_queue_remaining_*` file, else `jort_queue.jsonl.gz`). Adding this notebook's previous Output as input is a second safety
net (finished items skipped, failed ones retried). Check the first printed lines: `queue file`, `previous results found` and
`to do`. Session 1 (2026-11-08/09) did 1,286 items (half its time lost to answers that never ended, fixed since); session 2
(2026-11-09) found no previous Output and redid them (+684 new, 90 answered by the quick retry) → queue of 2026-11-10: 9,966
items, ~4 sessions. Bring each `llm_full.zip` back to the project (`test4/llm_full/kaggle/`)."""),
    ("code", """import os, subprocess, time, json, glob, sys, gzip, zipfile, shutil, urllib.request
from pathlib import Path
W = Path('/kaggle/working'); os.chdir(W)
MODEL, THINK = 'gpt-oss:20b', 'medium'
NUM_CTX, NUM_PREDICT = 16384, 9000           # output cap: ~15 tokens/s per request with 4 in parallel on a T4 -> ~10 min;
                                             # answers that loop end here (session 1: 9 in 10 good answers < 8,700 tokens)
TIMEOUT = 1500                               # client timeout, well above the cap: the server ends a long answer, not the client
FALLBACK_THINK = 'low'                       # an answer that hits the cap is asked again ONCE with this thinking level
HOURS = 11.0                                 # stop starting items after this (Kaggle stops a session at 12 h)
PER_GPU_PARALLEL = 4                         # requests in parallel per T4
SMOKE = False                                # True: 8 items per part
T_END = time.time() + HOURS * 3600
for d in (""" + DIRS + """, 'runs', 'logs'):
    Path(d).mkdir(parents=True, exist_ok=True)
# earlier sessions: their llm_full.zip (this notebook's Output added as input) -> unpacked, finished items are skipped
print('inputs:', sorted({str(Path(p).relative_to('/kaggle/input')).split('/')[0] for p in glob.glob('/kaggle/input/*/*')}))
prev = glob.glob('/kaggle/input/**/llm_full.zip', recursive=True) + glob.glob('/kaggle/input/**/runs/part*/relations.jsonl', recursive=True)
print('previous results found:', prev or 'NONE (fine when the queue file is a remaining-items queue)')
for z in glob.glob('/kaggle/input/**/llm_full.zip', recursive=True):
    with zipfile.ZipFile(z) as zz:
        for n in zz.namelist():
            if n.startswith('runs/') and n.endswith('relations.jsonl'):
                Path(n).parent.mkdir(parents=True, exist_ok=True)
                with open(n, 'ab') as fh:
                    fh.write(zz.read(n))
    print('previous output unpacked:', z)
for f in glob.glob('/kaggle/input/**/runs/part*/relations.jsonl', recursive=True):     # unpacked by Kaggle
    dst = Path('runs') / Path(f).parent.name / 'relations.jsonl'; dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, 'ab') as fh:
        fh.write(Path(f).read_bytes())
q = sorted(glob.glob('/kaggle/input/**/jort_queue_remaining_*.jsonl*', recursive=True), key=lambda p: Path(p).name, reverse=True) \
    or glob.glob('/kaggle/input/**/jort_queue.jsonl*', recursive=True)
assert q, 'add the dataset with jort_queue.jsonl.gz / jort_queue_remaining_<date>.jsonl.gz (Add data)'
print('queue file:', q[0])
if 'remaining' not in q[0] and not prev:
    print('WARNING: full queue and no previous results -> every item is done again. Upload the newest '
          'jort_queue_remaining_<date>.jsonl.gz or add the previous Output, unless this is the first session.')
op = gzip.open if q[0].endswith('.gz') else open
queue = [json.loads(l) for l in op(q[0], 'rt', encoding='utf-8') if l.strip()]
done = set()
for f in glob.glob('runs/part*/relations.jsonl'):
    for l in open(f, encoding='utf-8'):
        try:
            r = json.loads(l)
        except json.JSONDecodeError:
            continue
        if not r.get('error'):
            done.add(r['id'])
todo = [r for r in queue if r['id'] not in done]
print(f'{len(queue):,} items, {len(done & {r["id"] for r in queue}):,} done, {len(todo):,} to do')
for k in (0, 1):
    part = [r for r in todo if r.get('part', 0) == k][: 8 if SMOKE else None]
    with open(f'queue_part{k}.jsonl', 'w', encoding='utf-8') as fh:
        for r in part:
            fh.write(json.dumps(r, ensure_ascii=False) + '\\n')
    print(f'part {k}: {len(part):,} items')
!nvidia-smi --query-gpu=name,memory.total --format=csv"""),
    ("md", "## 0. Project files (copies of the project's files, written by `extract/make_full_notebook.py`)"),
    *[("writefile", f) for f in embedded(EMBED)],
    ("md", "## 1. Ollama"),
    ("code", INSTALL),
    ("md", """## 2. Servers: one per T4 if the model fits on one GPU (twice the throughput of one server split over both),
else one server over both GPUs. Checked from Ollama's own report (`/api/ps`: memory on the GPU = model size)."""),
    ("code", """SERVERS = []

def stop_servers():
    for p, _ in SERVERS:
        p.terminate()
    for p, _ in SERVERS:
        try: p.wait(30)
        except Exception: p.kill()
    SERVERS.clear(); time.sleep(5)

def api(port, path, body=None, timeout=900):
    req = urllib.request.Request(f'http://127.0.0.1:{port}{path}', data=None if body is None else json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read() or b'{}')

def start(mode, parallel):
    gpus = [('0', 11434), ('1', 11435)] if mode == 'per_gpu' else [('0,1', 11434)]
    for dev, port in gpus:
        e = dict(os.environ, CUDA_VISIBLE_DEVICES=dev, OLLAMA_HOST=f'127.0.0.1:{port}', OLLAMA_NUM_PARALLEL=str(parallel),
                 OLLAMA_KEEP_ALIVE='-1', OLLAMA_FLASH_ATTENTION='1', OLLAMA_SCHED_SPREAD='1' if mode == 'split' else '0')
        SERVERS.append((subprocess.Popen(['ollama', 'serve'], stdout=open(W / 'logs' / f'ollama_{port}.log', 'a'),
                                         stderr=subprocess.STDOUT, env=e), port))
    for _, port in SERVERS:
        for _ in range(60):
            try: api(port, '/api/tags', timeout=5); break
            except Exception: time.sleep(2)
    if not any(m['name'].startswith(MODEL) for m in api(SERVERS[0][1], '/api/tags').get('models', [])):
        t0 = time.time()
        r = subprocess.run(['ollama', 'pull', MODEL], capture_output=True, text=True,
                           env=dict(os.environ, OLLAMA_HOST=f'127.0.0.1:{SERVERS[0][1]}'))
        print('pull', MODEL, f'{time.time() - t0:.0f} s', r.stderr[-300:] if r.returncode else '')
    ok = True
    for _, port in SERVERS:          # load with the run's context size (another size would reload the model)
        api(port, '/api/generate', {'model': MODEL, 'prompt': 'OK', 'stream': False, 'think': THINK,
                                    'options': {'num_ctx': NUM_CTX, 'num_predict': 8}})
        for m in api(port, '/api/ps').get('models', []):
            frac = m.get('size_vram', 0) / max(1, m.get('size', 1))
            print(f'{mode} x{parallel} port {port}: {m["name"]} {m.get("size", 0) / 1e9:.1f} GB, {frac:.0%} on GPU')
            ok &= frac > 0.99
    return ok

for mode, par in [('per_gpu', PER_GPU_PARALLEL), ('per_gpu', max(1, PER_GPU_PARALLEL // 2)), ('split', 2 * PER_GPU_PARALLEL)]:
    if start(mode, par):
        MODE, PAR = mode, par
        break
    print(f'{mode} x{par}: part of the model on the CPU -> next setting'); stop_servers()
else:
    MODE, PAR = 'split', 2 * PER_GPU_PARALLEL; start(MODE, PAR)
print('using', MODE, 'parallel', PAR)
!nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv"""),
    ("md", "## 3. Read the items: one process per part, each on its server; `llm_full.zip` rebuilt every 15 min and at the end"),
    ("code", """def pack():
    subprocess.run('rm -f llm_full.zip && zip -qr llm_full.zip runs logs', shell=True, cwd=W)

minutes = max(5, (T_END - time.time()) / 60 - 20)
procs = []
for k in (0, 1):
    port = SERVERS[k % len(SERVERS)][1]
    e = dict(os.environ, LLM_PROVIDER='ollama', LLM_MODEL=MODEL, LLM_BASE_URL=f'http://127.0.0.1:{port}',
             LLM_NUM_CTX=str(NUM_CTX), LLM_NUM_PREDICT=str(NUM_PREDICT), LLM_EXTRA_BODY=json.dumps({'think': THINK}),
             LLM_TIMEOUT=str(TIMEOUT), LLM_FALLBACK_EXTRA_BODY=json.dumps({'think': FALLBACK_THINK}) if FALLBACK_THINK else '',
             LLM_CACHE=f'/tmp/llm_cache_part{k}')
    workers = PAR if MODE == 'per_gpu' else PAR // 2
    cmd = [sys.executable, '-m', 'ownership.collector.extract.run', '--notices', f'queue_part{k}.jsonl', '--out', f'runs/part{k}',
           '--workers', str(workers), '--max-minutes', f'{minutes:.0f}']
    procs.append(subprocess.Popen(cmd, stdout=open(W / 'logs' / f'run_part{k}.log', 'a'), stderr=subprocess.STDOUT, env=e))
print(f'{len(procs)} processes, budget {minutes:.0f} min'); t0 = t_pack = time.time()

def count():
    n = err = 0
    for f in glob.glob('runs/part*/relations.jsonl'):
        for l in open(f, encoding='utf-8'):
            n += 1; err += '"error": null' not in l
    return n, err

n0, _ = count()
while any(p.poll() is None for p in procs):
    time.sleep(30)
    if time.time() - t_pack > 900:
        pack(); t_pack = time.time()
        n, err = count()
        print(time.strftime('%H:%M'), f'{n - n0:,} items this session ({(n - n0) / ((time.time() - t0) / 3600):.0f} / hour), '
              f'{err} with errors', flush=True)
pack()
for k in (0, 1):
    print(f'--- part {k}:', (W / 'logs' / f'run_part{k}.log').read_text(errors='replace')[-800:])"""),
    ("md", "## 4. Summary"),
    ("code", """recs = {}
for f in glob.glob('runs/part*/relations.jsonl'):
    for l in open(f, encoding='utf-8'):
        r = json.loads(l)
        if r['id'] not in recs or not r.get('error'):
            recs[r['id']] = r
ok = [r for r in recs.values() if not r.get('error')]
links = [x for r in ok for x in r['relations'] if x.get('ok')]
print(f'{len(ok):,} of {len(queue):,} items done ({len(recs) - len(ok)} failed, retried next session); {len(links):,} links kept')
print(f"{sum('fallback' in r for r in ok):,} items answered by the fallback (think {FALLBACK_THINK}) after the output cap")
from collections import Counter
print(Counter(x['relation'] for x in links).most_common())
print(Counter((r.get('error') or '')[:60] for r in recs.values() if r.get('error')).most_common(5))
!ls -la {W}/llm_full.zip"""),
]


def main():
    nb = {"cells": [], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                    "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    for i, (kind, src) in enumerate(CELLS):
        if kind == "writefile":
            body = source(src).read_text(encoding="utf-8")
            src = f"%%writefile /kaggle/working/{src}\n" + (body if body.strip() else "# (empty file)\n")
            kind = "code"
        c = {"cell_type": "markdown" if kind == "md" else "code", "id": f"c{i:02d}", "metadata": {},
             "source": src.splitlines(keepends=True)}
        if kind == "code":
            c.update({"execution_count": None, "outputs": []})
        nb["cells"].append(c)
    p = Path(__file__).with_name("kaggle_llm_jort_full.ipynb")
    p.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print("->", p, f"({p.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
