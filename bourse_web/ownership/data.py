"""The app's data: a folder of files (settings.OWNERSHIP_DATA_DIR, installed with `manage.py ownership_data install`),
read by the analysis code in ownership/engine. One Store is loaded per web process (~3 s, ~400 MB) and shared by all
requests; it reloads by itself when the data folder is replaced. Each request / conversation works on a fork (same
data, own evidence references E1, D1 ...)."""
from __future__ import annotations

import json
import threading
from pathlib import Path

import pandas as pd
from django.conf import settings

_lock = threading.Lock()
_state: dict = {"store": None, "stamp": None, "cache": {}}
_listeners: list = []


def data_dir() -> Path:
    return Path(getattr(settings, "OWNERSHIP_DATA_DIR", Path(settings.BASE_DIR) / "data" / "ownership"))


def stamp() -> tuple:
    """Changes when the data folder is replaced (manifest and graph files)."""
    out = [str(data_dir())]
    for f in ("manifest.json", "graph/nodes.csv", "graph/edges.csv"):
        try:
            st = (data_dir() / f).stat()
            out.append((st.st_mtime_ns, st.st_size))
        except FileNotFoundError:
            out.append(None)
    return tuple(out)


def collector_dir() -> Path:
    """The collector's working folder (settings.OWNERSHIP_COLLECTOR_DIR)."""
    return Path(getattr(settings, "OWNERSHIP_COLLECTOR_DIR", settings.BASE_DIR / "data" / "collector"))


def last_update() -> dict | None:
    """Summary of the last weekly update (ownership.collector.weekly), or None."""
    p = collector_dir() / "logs" / "last_update.json"
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def ready() -> bool:
    return (data_dir() / "graph" / "edges.csv").exists() and (data_dir() / "graph" / "nodes.csv").exists()


def manifest() -> dict:
    p = data_dir() / "manifest.json"
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def store():
    """The shared Store (loaded at first use, again when the data changed)."""
    s = stamp()
    if _state["store"] is not None and s == _state["stamp"]:
        return _state["store"]
    with _lock:
        if _state["store"] is None or s != _state["stamp"]:
            from .engine.ask.store import Store
            st = Store(data_dir())
            if ready():
                st.edges, st.by_node, st.nodes
            _state.update(store=st, stamp=s, cache={})
            for f in _listeners:
                f()
    return _state["store"]


def view_store():
    """A per-request view of the shared data (own evidence references, nothing kept between requests)."""
    return store().fork()


def on_reload(f) -> None:
    _listeners.append(f)


def reset() -> None:
    with _lock:
        _state.update(store=None, stamp=None, cache={})
        for f in _listeners:
            f()


def cached(key: str, make):
    """A value computed once per data version (lists of all pairs / shocks, the price panel of the deep search)."""
    store()
    c = _state["cache"]
    if key not in c:
        with _lock:
            if key not in c:
                c[key] = make()
    return c[key]


def _csv(rel: str, **kw) -> pd.DataFrame:
    p = data_dir() / rel
    return pd.read_csv(p, dtype=str, keep_default_na=False, **kw) if p.exists() else pd.DataFrame()


def listed_pairs() -> list[dict]:
    return cached("pairs", lambda: _csv("graph/listed_links.csv").to_dict("records"))


def all_shocks() -> list[dict]:
    def make():
        frames = [_csv(f"contagion/shocks_{d}.csv").assign(direction=d) for d in ("down", "up")]
        s = pd.concat([f for f in frames if len(f)], ignore_index=True) if any(len(f) for f in frames) else pd.DataFrame()
        if not len(s):
            return []
        s["shock_id"] = s.direction + ":" + s.security_id + ":" + s.date
        c = _csv("contagion/shock_causes.csv")
        if len(c):
            s = s.merge(c[["shock_id", "cause", "summary", "doc", "doc_date", "quote", "verified"]], on="shock_id", how="left")
        name = {i: r["name"] for i, r in store().nodes.items()}
        s["name"] = s.security_id.map(name).fillna(s.security_id.str.split(":").str[-1])
        return s.fillna("").sort_values("date", ascending=False).to_dict("records")
    return cached("shocks", make)


def price_history(node_id: str, start: str | None = None, end: str | None = None) -> list[dict]:
    p = store()._prices
    d = p[p.security_id == node_id]
    if start:
        d = d[d.date >= start]
    if end:
        d = d[d.date <= end]
    return d.drop(columns=["security_id"]).sort_values("date").to_dict("records")


def exposure(company: str, date: str | None, direction: str = "down", depth: int = 4, wmin: float = 0.002,
             days: int = 30) -> dict:
    """Deep search around one company (engine.contagion.analyse), as plain lists for the page."""
    import math
    from .engine.contagion.exposure import Exposure, analyse
    E = cached("exposure", lambda: Exposure(data_dir()))
    r = analyse(E, company, date or str(E.P.dates[-1]), direction, depth, wmin, days)

    def rows(df):
        out = []
        for x in df.to_dict("records") if len(df) else []:
            out.append({k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in x.items()})
        return out
    src = rows(r["sources"])
    for x in src:
        x["steps_list"] = [{"id": a, "name": E.name.get(a, a), "tie": k} for a, k in zip(x["path"][1:], x["kind_list"])]
        x["start"] = {"id": x["path"][0], "name": E.name.get(x["path"][0], x["path"][0])}
    u = r["unlisted"]
    return {**{k: r[k] for k in ("id", "company", "date", "direction", "days", "total", "own")},
            "sources": src, "moving": rows(r["moving"]),
            "n_unlisted": len(u), "n_unlisted_in_force": int(u.in_force.sum()) if len(u) else 0,
            "unlisted_trouble": rows(u[u.trouble]) if len(u) else []}