"""Thin wrapper around Kaggle's official command-line tool (`pip install kaggle`, version 2.x).

Credentials (never in the code, never on GitHub): in the project's .env file
    KAGGLE_USERNAME=<your kaggle user name>
    KAGGLE_API_TOKEN=<token from kaggle.com/settings -> API -> Generate New Token>
(or the token in ~/.kaggle/access_token, or a legacy ~/.kaggle/kaggle.json).

Everything is private: the queue dataset is created private, the notebooks are pushed with "is_private": true.
`run` is injectable so the tests can replace the real CLI.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path


class KaggleError(RuntimeError):
    pass


def _cli_run(args: list[str], timeout: int = 900) -> str:
    exe = shutil.which("kaggle")
    if not exe:
        raise KaggleError("the Kaggle tool is not installed: pip install kaggle")
    r = subprocess.run([exe, *args], capture_output=True, text=True, timeout=timeout, env=dict(os.environ))
    out = (r.stdout or "") + (r.stderr or "")
    if r.returncode != 0:
        raise KaggleError(f"kaggle {' '.join(args[:3])} failed ({r.returncode}): {out.strip()[-600:]}")
    return out


class Kaggle:
    def __init__(self, user: str | None = None, run=_cli_run):
        self.run = run
        self.user = user or os.environ.get("KAGGLE_USERNAME") or self._user_from_files()
        if not self.user:
            raise KaggleError("unknown Kaggle user name: put KAGGLE_USERNAME=<name> in the file .env")

    @staticmethod
    def _user_from_files() -> str:
        p = Path(os.environ.get("KAGGLE_CONFIG_DIR", Path.home() / ".kaggle")) / "kaggle.json"
        if p.exists():
            return json.loads(p.read_text()).get("username", "")
        return ""

    # ---- datasets ---------------------------------------------------------------------------------------------------
    def dataset_exists(self, slug: str) -> bool:
        """From the list of the user's own datasets (asking the status of a dataset that does not exist answers 403)."""
        out = self.run(["datasets", "list", "--mine", "-s", slug, "--csv"], 120)
        return any(line.split(",")[0].strip() == f"{self.user}/{slug}" for line in out.splitlines()[1:])

    def dataset_upload(self, folder: Path, slug: str, title: str, message: str) -> None:
        """Create the private dataset the first time, then a new version (old files are replaced by the folder's)."""
        (folder / "dataset-metadata.json").write_text(json.dumps(
            {"title": title, "id": f"{self.user}/{slug}", "licenses": [{"name": "other"}]}), encoding="utf-8")
        if self.dataset_exists(slug):
            self.run(["datasets", "version", "-p", str(folder), "-m", message, "-q"])
        else:
            self.run(["datasets", "create", "-p", str(folder), "-q"])

    def dataset_wait_ready(self, slug: str, minutes: float = 20, sleep=time.sleep) -> None:
        t_end = time.time() + minutes * 60
        while True:
            st = self.run(["datasets", "status", f"{self.user}/{slug}"], 120).strip().lower()
            if "ready" in st:
                return
            if "error" in st or "fail" in st:
                raise KaggleError(f"dataset {slug}: {st}")
            if time.time() > t_end:
                raise KaggleError(f"dataset {slug} still not ready after {minutes} min ({st})")
            sleep(20)

    # ---- notebooks --------------------------------------------------------------------------------------------------
    def kernel_push(self, folder: Path, slug: str, notebook: Path, datasets: list[str], accelerator: str = "NvidiaTeslaT4",
                    timeout_s: int | None = None) -> str:
        """Upload the notebook as a private kernel and start a run (GPU, internet on). Returns '<user>/<slug>'."""
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copy(notebook, folder / "notebook.ipynb")
        (folder / "kernel-metadata.json").write_text(json.dumps({
            "id": f"{self.user}/{slug}", "title": slug.replace("-", " "), "code_file": "notebook.ipynb",
            "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
            "enable_internet": True, "dataset_sources": [f"{self.user}/{d}" for d in datasets],
            "competition_sources": [], "kernel_sources": [], "model_sources": []}, indent=1), encoding="utf-8")
        args = ["kernels", "push", "-p", str(folder), "--accelerator", accelerator]
        if timeout_s:
            args += ["-t", str(int(timeout_s))]
        self.run(args, 600)
        return f"{self.user}/{slug}"

    def kernel_status(self, ref: str) -> str:
        """queued | running | complete | error | cancelled | unknown."""
        out = self.run(["kernels", "status", ref], 120).lower()
        for k in ("complete", "error", "cancel", "running", "queued"):
            if k in out:
                return {"cancel": "cancelled"}.get(k, k)
        return "unknown"

    def kernel_wait(self, ref: str, hours: float = 12.5, poll_minutes: float = 5, log=print, sleep=time.sleep) -> str:
        t_end, last = time.time() + hours * 3600, None
        while True:
            try:
                st = self.kernel_status(ref)
            except KaggleError as e:               # a network hiccup must not lose a running session
                log(f"status check failed (will retry): {e}")
                st = "unknown"
            if st != last:
                log(f"{time.strftime('%H:%M')} {ref}: {st}")
                last = st
            if st in ("complete", "error", "cancelled"):
                return st
            if time.time() > t_end:
                return "timeout"
            sleep(poll_minutes * 60)

    def kernel_output(self, ref: str, dest: Path, pattern: str | None = None) -> list[Path]:
        dest.mkdir(parents=True, exist_ok=True)
        args = ["kernels", "output", ref, "-p", str(dest), "-o", "-q"]
        if pattern:
            args += ["--file-pattern", pattern]
        self.run(args, 1800)
        return sorted(p for p in dest.rglob("*") if p.is_file())
