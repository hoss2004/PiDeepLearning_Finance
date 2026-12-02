"""Shared, polite HTTP client + download catalogue for all scrapers.

Rules baked in (keep them):
- obeys robots.txt (a site that disallows crawling is skipped, e.g. cbf.org.tn)
- one request every `delay` seconds per run, retries with backoff on 429/5xx
- identifies itself with a User-Agent containing your contact email
- never re-downloads a file already in the catalogue (safe to stop/restart)
- records provenance for every file: url, sha256, source, date, fetched_at
"""
from __future__ import annotations

import csv
import hashlib
import os
import re
import time
import urllib.robotparser
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin, urlparse, unquote

import requests
from bs4 import BeautifulSoup

DEFAULT_UA = os.environ.get(
    "SCRAPER_UA", "ownership-graph-research/0.1 (academic research; contact: set SCRAPER_UA env var)")


class PoliteClient:
    def __init__(self, delay: float = 1.5, user_agent: str = DEFAULT_UA, timeout: int = 60,
                 respect_robots: bool = True, verify_tls: bool = True):
        self.s = requests.Session()
        self.s.headers.update({"User-Agent": user_agent, "Accept-Language": "fr,en;q=0.8,ar;q=0.6"})
        self.delay, self.timeout, self.verify = delay, timeout, verify_tls
        self.respect_robots = respect_robots
        self._robots: dict[str, urllib.robotparser.RobotFileParser | None] = {}
        self._last = 0.0

    # -- robots ---------------------------------------------------------------
    def allowed(self, url: str) -> bool:
        if not self.respect_robots:
            return True
        p = urlparse(url)
        root = f"{p.scheme}://{p.netloc}"
        if root not in self._robots:
            rp = urllib.robotparser.RobotFileParser()
            try:
                r = self.s.get(root + "/robots.txt", timeout=20, verify=self.verify)
                if r.status_code == 200:
                    rp.parse(r.text.splitlines())
                else:
                    rp = None          # no robots.txt -> allowed
            except requests.RequestException:
                rp = None
            self._robots[root] = rp
        rp = self._robots[root]
        return True if rp is None else rp.can_fetch(self.s.headers["User-Agent"], url)

    # -- requests -------------------------------------------------------------
    def _wait(self):
        dt = time.monotonic() - self._last
        if dt < self.delay:
            time.sleep(self.delay - dt)
        self._last = time.monotonic()

    def request(self, method: str, url: str, retries: int = 4, **kw) -> requests.Response | None:
        if not self.allowed(url):
            print(f"  [robots] disallowed, skipping: {url}")
            return None
        for attempt in range(retries):
            self._wait()
            try:
                r = self.s.request(method, url, timeout=self.timeout, verify=self.verify, **kw)
            except requests.RequestException as e:
                print(f"  [net] {e.__class__.__name__} on {url} (attempt {attempt + 1})")
                time.sleep(min(60, 3 * 2 ** attempt))
                continue
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(float(r.headers.get("Retry-After", 0) or 0) or min(60, 3 * 2 ** attempt))
                continue
            return r
        return None

    def get(self, url, **kw):
        return self.request("GET", url, **kw)

    def soup(self, url, **kw) -> BeautifulSoup | None:
        r = self.get(url, **kw)
        if r is None or r.status_code != 200:
            return None
        return BeautifulSoup(r.content, "lxml")


class Catalog:
    """CSV of every downloaded file. The single source of provenance.
    Files moved to the storage machine (move_to_remote.sh) count as present: their paths are listed in
    <out>/bvmt/filings_remote_manifest.sha256 (relative to <out>/bvmt/filings/). Writes take a file lock and
    merge with rows other processes added meanwhile (several commands may run at the same time)."""
    FIELDS = ["url", "path", "sha256", "bytes", "source", "doc_type", "company", "title", "doc_date", "fetched_at"]

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.rows: dict[str, dict] = self._read()
        self.remote: set[str] = set()
        man = self.path.parent / "bvmt" / "filings_remote_manifest.sha256"
        self.filings_dir = self.path.parent / "bvmt" / "filings"
        if man.exists():
            with man.open(encoding="utf-8") as f:
                self.remote = {line.rstrip("\n").split("  ", 1)[1] for line in f if "  " in line}

    def _read(self) -> dict[str, dict]:
        rows = {}
        if self.path.exists():
            with self.path.open(encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    rows[row["url"]] = row
        return rows

    def on_remote(self, path: str) -> bool:
        try:
            return str(Path(path).relative_to(self.filings_dir)) in self.remote
        except ValueError:
            return False

    def has(self, url: str) -> bool:
        if url not in self.rows:
            return False
        p = self.rows[url]["path"]
        return Path(p).exists() or self.on_remote(p)

    def _locked(self):
        import fcntl
        lock = open(self.path.with_suffix(".lock"), "w")
        fcntl.flock(lock, fcntl.LOCK_EX)
        return lock

    def add(self, **row):
        row = {k: row.get(k, "") for k in self.FIELDS}
        new = row["url"] not in self.rows
        self.rows[row["url"]] = row
        if new and self.path.exists():
            with self._locked():
                with self.path.open("a", encoding="utf-8", newline="") as f:
                    csv.DictWriter(f, self.FIELDS).writerow(row)
        else:
            self.save(changed=[row["url"]])

    def save(self, changed: list[str] | None = None):
        """Rewrite the file: rows on disk (maybe added by another process) + this process's rows. With `changed`,
        only those urls are taken from memory, the rest from disk."""
        with self._locked():
            disk = self._read()
            mine = {u: self.rows[u] for u in changed} if changed is not None else self.rows
            disk.update(mine)
            self.rows.update({u: r for u, r in disk.items() if u not in self.rows})
            tmp = self.path.with_suffix(".tmp")
            with tmp.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, self.FIELDS)
                w.writeheader()
                w.writerows(disk.values())
            tmp.replace(self.path)


def download(client: PoliteClient, catalog: Catalog, url: str, dest_dir: str | Path, **meta) -> Path | None:
    """Download once; record provenance. Returns local path or None."""
    if catalog.has(url):
        row = catalog.rows[url]
        # first fetched by the generic mirror: let the dedicated command claim it (proper folder + metadata)
        if row.get("doc_type", "").startswith("mirror:") and not str(meta.get("doc_type", "")).startswith("mirror:") \
                and Path(row["path"]).exists():
            src = Path(row["path"])
            dest = Path(dest_dir) / src.name
            if src.resolve() != dest.resolve():
                dest.parent.mkdir(parents=True, exist_ok=True)
                src.replace(dest)
            row.update({k: v for k, v in meta.items() if v not in (None, "")})
            row["path"] = str(dest)
            catalog.save(changed=[url])
            return dest
        return Path(row["path"])
    r = client.get(url)
    if r is None or r.status_code != 200 or not r.content:
        return None
    ctype = r.headers.get("Content-Type", "")
    if url.lower().endswith(".pdf") and ("text/html" in ctype or not r.content.startswith(b"%PDF")):
        return None                                   # error page served with 200
    name = safe_name(unquote(urlparse(url).path.rsplit("/", 1)[-1]) or "index.html")
    dest = Path(dest_dir) / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.read_bytes() != r.content and any(
            row["path"] == str(dest) and u != url for u, row in catalog.rows.items()):
        # same file name, other url, other content (e.g. "comar.pdf" twice in one month): keep both
        dest = dest.with_name(f"{dest.stem}__{hashlib.sha1(url.encode()).hexdigest()[:8]}{dest.suffix}")
    dest.write_bytes(r.content)
    catalog.add(url=url, path=str(dest), sha256=hashlib.sha256(r.content).hexdigest(), bytes=len(r.content),
                fetched_at=datetime.now(timezone.utc).isoformat(timespec="seconds"), **meta)
    return dest


def safe_name(name: str) -> str:
    name = re.sub(r"[^\w.\-()]+", "_", name, flags=re.UNICODE).strip("_")
    return name[:180] or "file"


ROW_TAGS = ("tr", "li", "article")
ROW_CLASSES = re.compile(r"views-row|row|item|card|teaser|result", re.I)


def row_text(a) -> str:
    """Text of the listing row around a link (Drupal views: tr / div.views-row / li)."""
    node = a
    for _ in range(6):
        node = node.parent
        if node is None:
            break
        if node.name in ROW_TAGS or (node.name == "div" and ROW_CLASSES.search(" ".join(node.get("class", [])))):
            return " ".join(node.get_text(" ", strip=True).split())[:500]
    return " ".join(a.get_text(" ", strip=True).split())[:500]


def links(soup: BeautifulSoup, base: str, pattern: str | re.Pattern) -> list[tuple[str, str]]:
    """All (absolute_url, row_context) whose href matches pattern, de-duplicated, in page order."""
    rx = re.compile(pattern, re.I) if isinstance(pattern, str) else pattern
    seen, out = set(), []
    for a in soup.find_all("a", href=True):
        href = urljoin(base, a["href"].strip())
        if rx.search(href) and href not in seen:
            seen.add(href)
            out.append((href, row_text(a)))
    return out


DATE_RX = re.compile(r"\b(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{4})\b")


def find_date(text: str) -> str:
    m = DATE_RX.search(text or "")
    if not m:
        return ""
    d, mth, y = map(int, m.groups())
    try:
        return datetime(y, mth, d).date().isoformat()
    except ValueError:
        return ""
