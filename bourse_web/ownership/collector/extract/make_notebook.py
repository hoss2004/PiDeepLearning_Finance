"""Writes extract/kaggle_llm_compare.ipynb (python -m ownership.collector.extract.make_notebook). Edit the cells here, not in the .ipynb.
The project files the notebook needs (code + the 60 hand-labelled JORT notices) are embedded as %%writefile cells,
so the notebook runs on Kaggle without any dataset."""
from __future__ import annotations

import json
import os
from pathlib import Path

WEB = Path(__file__).resolve().parents[3]
DEV = Path(os.environ.get("OWNERSHIP_DEV_DIR") or ".").resolve()
EMBED = ["ownership/__init__.py", "ownership/engine/__init__.py", "ownership/engine/llm.py", "ownership/collector/__init__.py",
         "ownership/collector/extract/__init__.py", "ownership/collector/extract/schema.py", "ownership/collector/extract/run.py",
         "ownership/collector/extract/evaluate.py", "extract/gold/jort_sample.jsonl", "extract/gold/jort_gold.jsonl"]

CELLS = [
    ("md", """# Which free LLM extracts company links best? (Kaggle, GPU T4 x2, Internet on)

60 JORT legal notices about BVMT-related companies (incorporations, share transfers, board / auditor appointments, mergers,
business sales and leases, capital increases, meeting agendas) were labelled by hand: **97 links, 23 notices with none**.
Every model gets the same instructions (`extract/schema.py` GUIDE) and must answer in the same JSON format (Ollama forces
the format). Each link must carry an exact quote; links whose quote is not in the text are dropped before scoring.

**Scores**: F1 on links (same relation + same subject and object), `f1_strict` (+ same action: appointed / renewed /
ended / acquired...), made-up links on notices without any, then on matched links the share with the right role,
counterparty, numbers, date, registry id; seconds per notice (4 notices in parallel).

**Run**: *Save Version → Save & Run All (Commit)*; the results stay in the version's **Output** tab: `llm_runs.zip`
(rebuilt after every model) with `runs/<model>/relations.jsonl`, `scores.txt`, `errors_<model>.csv`.
Models are pulled from ollama.com; a tag that does not exist is skipped. ~10-20 min per model."""),
    ("code", """import os, subprocess, time, json, glob, sys
from pathlib import Path
W = Path('/kaggle/working'); os.chdir(W)
# Round 2 (2026-11-08): the 3 best of round 1 + thinking variants. Round 1 (7 models, rescored with the fixed scorer):
# F1 gpt-oss:20b 0.77, qwen3:30b 0.71, qwen3:14b 0.68, mistral-small3.2 0.63 (makes up links on 18/23 empty notices),
# gemma3:12b 0.58, qwen3:8b 0.48, gemma4:26b 0.47 (14 notices failed: thinking used the whole output budget).
# (tag, think): think False = off, True = on, 'low' / 'medium' = gpt-oss effort; None = do not send the switch.
# A missing tag is skipped.
MODELS = [
    ('qwen3:30b', False), ('gpt-oss:20b', 'low'), ('qwen3:14b', False), ('gemma4:26b', False),
    ('qwen3:30b', True), ('gpt-oss:20b', 'medium'),
]
WORKERS = 4                        # notices in parallel (OLLAMA_NUM_PARALLEL)
SMOKE = False                      # True: 5 notices per model
for d in ('ownership/engine', 'ownership/collector/extract', 'extract/gold', 'runs', 'llm_cache'):
    Path(d).mkdir(parents=True, exist_ok=True)"""),
    ("md", "## 0. Project files (copies of the project's files, written by `extract/make_notebook.py`)"),
    *[("writefile", f) for f in EMBED],
    ("md", "## 1. Ollama server"),
    ("code", """!apt-get -qq update > /dev/null 2>&1; apt-get -qq install -y zstd pciutils lshw > /dev/null 2>&1
!pip -q install rapidfuzz
import shutil

def install_ollama():
    # ollama.com's install script, retried (run of 2026-11-08 stopped on an HTTP 504 from ollama.com); then the release
    # archive from GitHub (same files the script installs: bin/ollama + lib/ollama with the CUDA libraries, into /usr)
    for i in range(4):
        if shutil.which('ollama'):
            return
        r = subprocess.run('curl -fsSL --retry 3 https://ollama.com/install.sh | sh', shell=True, capture_output=True, text=True)
        if shutil.which('ollama'):
            return
        print(f'install.sh attempt {i + 1} failed: {(r.stderr or r.stdout).strip()[-300:]}', flush=True)
        time.sleep(30 * (i + 1))
    base = 'https://github.com/ollama/ollama/releases/latest/download/'
    for name, unpack in [('ollama-linux-amd64.tar.zst', 'zstd -d -c /tmp/ollama_pkg | tar -x -C /usr'),
                         ('ollama-linux-amd64.tgz', 'tar -xzf /tmp/ollama_pkg -C /usr')]:
        r = subprocess.run(f'curl -fsSL --retry 3 -o /tmp/ollama_pkg {base}{name} && {unpack}', shell=True,
                           capture_output=True, text=True)
        if shutil.which('ollama'):
            print('Ollama installed from GitHub:', name)
            return
        print(f'GitHub {name}: {(r.stderr or r.stdout).strip()[-300:]}', flush=True)
    raise SystemExit('Ollama could not be installed (ollama.com and GitHub failed): run the notebook again later')

install_ollama()
print(subprocess.run(['ollama', '--version'], capture_output=True, text=True).stdout)
env = dict(os.environ, OLLAMA_NUM_PARALLEL=str(WORKERS), OLLAMA_KEEP_ALIVE='30m', OLLAMA_FLASH_ATTENTION='1')
server = subprocess.Popen(['ollama', 'serve'], stdout=open(W / 'ollama.log', 'w'), stderr=subprocess.STDOUT, env=env)
for _ in range(60):
    if subprocess.run(['ollama', 'list'], capture_output=True).returncode == 0:
        break
    time.sleep(2)
print(open(W / 'ollama.log').read()[-1500:])"""),
    ("md", "## 2. Each model on the 60 notices"),
    ("code", """def slug(m, think): return m.replace(':', '_').replace('/', '_') + ('' if think in (False, None) else f'_think-{think}'.replace('True', 'on'))

def zip_all():
    subprocess.run('rm -f llm_runs.zip && zip -qr llm_runs.zip runs scores.txt errors_*.csv ollama.log 2>/dev/null', shell=True)

for m, think in MODELS:
    t0 = time.time()
    p = subprocess.run(['ollama', 'pull', m], capture_output=True, text=True)
    if p.returncode:
        print(f'{m}: pull failed, skipped ({p.stderr.strip()[-200:]})'); continue
    print(f'{m}: pulled in {time.time() - t0:.0f} s', flush=True)
    thinks = think not in (False, None)          # reasoning needs a larger output budget and context
    e = dict(os.environ, LLM_PROVIDER='ollama', LLM_MODEL=m, LLM_CACHE=str(W / 'llm_cache' / slug(m, think)),
             LLM_NUM_CTX='16384' if thinks else '8192', LLM_NUM_PREDICT='12288' if thinks else '4096',
             LLM_EXTRA_BODY=json.dumps({} if think is None else {'think': think}))
    out = f'runs/{slug(m, think)}'
    cmd = [sys.executable, '-m', 'ownership.collector.extract.run', '--notices', 'extract/gold/jort_sample.jsonl', '--out', out,
           '--workers', str(WORKERS)] + (['--limit', '5'] if SMOKE else [])
    t1 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, env=e)
    Path(out).mkdir(parents=True, exist_ok=True)
    Path(out, '_wall.txt').write_text(f'{time.time() - t1:.0f} s for the run (pull excluded), {WORKERS} in parallel\\n')
    print(r.stdout[-600:], r.stderr[-1500:] if r.returncode else '', f'[{time.time() - t0:.0f} s]', flush=True)
    later = [x for x, _ in MODELS[MODELS.index((m, think)) + 1:]]
    subprocess.run(['ollama', 'stop', m], capture_output=True)
    if m not in later:
        subprocess.run(['ollama', 'rm', m], capture_output=True)      # free the disk unless a later variant needs it
    zip_all()"""),
    ("md", "## 3. Scores"),
    ("code", """runs = sorted(glob.glob('runs/*/relations.jsonl'))
r = subprocess.run([sys.executable, '-m', 'ownership.collector.extract.evaluate', '--gold', 'extract/gold/jort_gold.jsonl', '--pred', *runs],
                   capture_output=True, text=True)
print(r.stdout, r.stderr[-2000:]); open('scores.txt', 'w').write(r.stdout)
for p in runs:                     # misses / extras / wrong fields, one file per model
    subprocess.run([sys.executable, '-m', 'ownership.collector.extract.evaluate', '--gold', 'extract/gold/jort_gold.jsonl', '--pred', p,
                    '--errors', f'errors_{Path(p).parent.name}.csv'], capture_output=True)
zip_all(); print(os.path.getsize('llm_runs.zip') // 1024, 'KB')"""),
]


def main():
    nb = {"cells": [], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                    "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    for i, (kind, src) in enumerate(CELLS):
        if kind == "writefile":
            body = (WEB / src if src.startswith("ownership/") else DEV / src).read_text(encoding="utf-8")
            # IPython refuses %%writefile with an empty body ("cell magic, but the cell body is empty"): empty
            # files such as __init__.py get a comment line
            src = f"%%writefile /kaggle/working/{src}\n" + (body if body.strip() else "# (empty file)\n")
            kind = "code"
        c = {"cell_type": "markdown" if kind == "md" else "code", "id": f"c{i:02d}", "metadata": {},
             "source": src.splitlines(keepends=True)}
        if kind == "code":
            c.update({"execution_count": None, "outputs": []})
        nb["cells"].append(c)
    p = Path(__file__).with_name("kaggle_llm_compare.ipynb")
    p.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print("->", p, f"({p.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
