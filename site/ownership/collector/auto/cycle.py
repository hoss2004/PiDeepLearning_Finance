"""One automatic cycle: plan -> upload the queues -> run each notebook on Kaggle -> download -> import -> rebuild.

State in <out>/auto/state.json, saved after every step: a cycle interrupted (laptop off, network down) continues where it
stopped the next time `python -m ownership.collector.auto run` is started; a finished cycle is archived in <out>/auto/history.jsonl.
Log: <out>/logs/auto_<date>.log. One cycle at a time (lock file).

Stages per task: planned -> pushed -> complete | error | timeout -> downloaded -> imported (or skipped when nothing new).
"""
from __future__ import annotations

import fcntl
import json
import os
import shutil
import time
from pathlib import Path

from ownership.collector.auto.kaggle import Kaggle, KaggleError
from ownership.collector.auto.tasks import TASKS

DATASET = "bourse-auto-queues"


def export_to_web_app(out: Path, log) -> None:
    """The web app's data folder (ownership.collector.export: OWNERSHIP_DATA_DIR, default data/ownership of the web
    project). A failure here is logged, not fatal: the collector's files are updated; the export can be run again."""
    try:
        from ownership.collector.export import data_dir, export
        export(out, data_dir(), log=log)
    except Exception as e:                                # noqa: BLE001
        log(f"web app export failed (the files are updated): {type(e).__name__}: {e}; "
            "run python -m ownership.collector.export again")


def dev_folder() -> Path | None:
    """The development folder (OWNERSHIP_DEV_DIR, else the current folder) when it holds the local viewers
    (webapp/build.py, guide/build.py: person names, never published); None on a server."""
    d = Path(os.environ.get("OWNERSHIP_DEV_DIR") or ".").resolve()
    return d if (d / "webapp" / "build.py").exists() and (d / "guide" / "build.py").exists() else None


class Cycle:
    def __init__(self, out: str | Path = "test4", tasks: list[str] | None = None, kaggle: Kaggle | None = None,
                 dry_run: bool = False, hours: float = 12.5, poll_minutes: float = 5, sleep=time.sleep,
                 refresh: bool = True):
        self.out = Path(out)
        self.dir = self.out / "auto"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.names = tasks or list(TASKS)
        self.dry, self.hours, self.poll, self.sleep, self.do_refresh = dry_run, hours, poll_minutes, sleep, refresh
        (self.out / "logs").mkdir(parents=True, exist_ok=True)
        self.logf = self.out / "logs" / f"auto_{time.strftime('%Y-%m-%d_%H%M')}.log"
        self._kaggle = kaggle
        self.state_p = self.dir / "state.json"
        self.state = json.loads(self.state_p.read_text()) if self.state_p.exists() else {}

    def log(self, msg: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        with open(self.logf, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    @property
    def kaggle(self) -> Kaggle:
        if self._kaggle is None:
            self._kaggle = Kaggle()
        return self._kaggle

    def save(self) -> None:
        self.state_p.write_text(json.dumps(self.state, indent=1, ensure_ascii=False), encoding="utf-8")

    # ---- steps ----------------------------------------------------------------------------------------------------
    def plan(self) -> None:
        tag = time.strftime("%Y%m%d")
        work = self.dir / "work"
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        self.state = {"cycle": tag, "started": time.strftime("%Y-%m-%d %H:%M"), "tasks": {}}
        for n in self.names:
            t = TASKS[n](self.out, self.log)
            try:
                q, k = t.plan(tag, work, keep=not self.dry)
            except Exception as e:                    # one task failing to plan must not block the others
                self.log(f"[{n}] planning failed: {e}")
                self.state["tasks"][n] = {"stage": "plan_failed", "error": str(e)}
                continue
            self.state["tasks"][n] = {"stage": "planned" if k else "skipped", "items": k, "queue": str(q) if q else ""}
        self.save()

    def upload(self) -> None:
        todo = {n: s for n, s in self.state["tasks"].items() if s["stage"] == "planned"}
        if not todo or self.state.get("uploaded"):
            return
        folder = self.dir / "upload"
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        for s in todo.values():
            shutil.copy(s["queue"], folder / Path(s["queue"]).name)
        self.log(f"upload {len(todo)} queue file(s) to the private dataset {DATASET}")
        if self.dry:
            self.log("(dry run: nothing sent)")
            return
        self.kaggle.dataset_upload(folder, DATASET, "bourse auto queues", f"cycle {self.state['cycle']}")
        self.kaggle.dataset_wait_ready(DATASET, sleep=self.sleep)
        self.state["uploaded"] = time.strftime("%Y-%m-%d %H:%M")
        self.save()

    def run_task(self, n: str) -> None:
        s, t = self.state["tasks"][n], TASKS[n](self.out, self.log)
        if s["stage"] == "planned":
            if self.dry:
                self.log(f"[{n}] dry run: would push notebook {t.slug} for {s['items']} item(s)")
                return
            nb = t.notebook()
            ref = self.kaggle.kernel_push(self.dir / "kernels" / n, t.slug, nb, [DATASET])
            s.update(stage="pushed", kernel=ref, pushed=time.strftime("%Y-%m-%d %H:%M"))
            self.save()
            self.log(f"[{n}] notebook started on Kaggle: {ref} ({s['items']} items)")
        if s["stage"] == "pushed":
            st = self.kaggle.kernel_wait(s["kernel"], self.hours, self.poll, self.log, self.sleep)
            s.update(stage=st, finished=time.strftime("%Y-%m-%d %H:%M"))
            self.save()
            if st == "timeout":
                self.log(f"[{n}] still running after {self.hours} h: run `python -m ownership.collector.auto run` again later to continue waiting")
                s["stage"] = "pushed"
                self.save()
                return
        if s["stage"] in ("complete", "error", "cancelled"):
            # an error or a stop can still leave the zip of the items read so far (rebuilt every 15 min): keep it
            tmp = self.dir / "download" / n
            shutil.rmtree(tmp, ignore_errors=True)
            try:
                files = self.kaggle.kernel_output(s["kernel"], tmp, pattern=t.zip_name.replace(".", r"\."))
            except KaggleError as e:
                self.log(f"[{n}] download failed: {e}")
                return
            z = next((f for f in files if f.name == t.zip_name), None)
            if not z:
                self.log(f"[{n}] no {t.zip_name} in the notebook output ({s['stage']}); see the notebook log on Kaggle")
                s["stage"] = "no_output"
                self.save()
                return
            dest = self.out / t.kaggle_dir / f"{t.zip_name[:-4]}_auto_{self.state['cycle']}.zip"
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(z), dest)
            shutil.rmtree(tmp, ignore_errors=True)
            s.update(stage="downloaded", result=str(dest))
            self.save()
            self.log(f"[{n}] result saved: {dest}")
        if s["stage"] == "downloaded":
            t.import_results()
            s["stage"] = "imported"
            self.save()
            self.log(f"[{n}] imported")

    def refresh(self) -> None:
        """Rebuild what depends on the new links / causes (graph, dated links, front ends, search index)."""
        done = [n for n, s in self.state["tasks"].items() if s["stage"] == "imported"]
        if not done or self.state.get("refreshed") or self.dry or not self.do_refresh:
            return
        from ownership.collector.auto.tasks import _sh
        out = self.out.resolve()
        if {"jort", "reports"} & set(done):
            _sh(["ownership.collector.scrapers.graph_tables", "--out", str(out)], self.log)
        dev = dev_folder()
        if dev:                                            # local viewers, only on the development machine
            if {"jort", "reports"} & set(done):
                _sh(["webapp.build", "--graph", str(out / "graph"), "--out", str(out / "graph" / "web")], self.log, cwd=dev)
            _sh(["guide.build", "--out", str(out)], self.log, cwd=dev)
        _sh(["ownership.engine.ask", "index", "--out", str(out)], self.log)
        export_to_web_app(self.out, self.log)
        self.state["refreshed"] = time.strftime("%Y-%m-%d %H:%M")
        self.save()

    def finish(self) -> None:
        open_stages = {"planned", "pushed", "complete", "error", "cancelled", "downloaded"}
        if any(s["stage"] in open_stages for s in self.state.get("tasks", {}).values()):
            return
        with open(self.dir / "history.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(self.state, ensure_ascii=False) + "\n")
        self.state["closed"] = time.strftime("%Y-%m-%d %H:%M")
        self.save()
        self.log("cycle closed: " + ", ".join(f"{n} {s['stage']} ({s.get('items', 0)} items)" for n, s in self.state["tasks"].items()))

    # ---- all ------------------------------------------------------------------------------------------------------
    def run(self) -> dict:
        lock = open(self.dir / ".lock", "w")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.log("another cycle is running: nothing to do")
            return self.state
        try:
            if not self.state or self.state.get("closed"):
                self.plan()
            else:
                self.log(f"continuing cycle {self.state['cycle']}")
            try:
                self.upload()
            except KaggleError as e:
                self.log(f"upload failed: {e} (run `python -m ownership.collector.auto run` again to retry; the plan is kept)")
                return self.state
            for n in self.names:
                if n in self.state["tasks"]:
                    try:
                        self.run_task(n)
                    except (KaggleError, RuntimeError) as e:
                        self.log(f"[{n}] stopped: {e} (run `python -m ownership.collector.auto run` again to continue)")
            self.refresh()
            if not self.dry:
                self.finish()
            return self.state
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
