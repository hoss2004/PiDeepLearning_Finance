"""Les données du module Actionnariat : un dossier de fichiers (graphe, cours, chocs, contagion) lu par le moteur
(ownership/engine). Version FastAPI de l'app Django d'origine : plus de `django.conf.settings`, le dossier vient de la
variable d'environnement OWNERSHIP_DATA_DIR (par défaut <projet>/data/ownership).

Un seul Store est chargé par processus (~3 s, ~400 Mo) et partagé par toutes les requêtes ; il se recharge tout seul
quand le dossier de données est remplacé. Chaque requête travaille sur une copie légère (fork) avec ses propres
références de preuves (E1, D1…)."""
from __future__ import annotations

import json
import math
import os
import threading
from pathlib import Path

import pandas as pd

PROJET = Path(__file__).resolve().parents[2]          # site/ownership/data.py -> racine du projet

_lock = threading.Lock()
_state: dict = {"store": None, "stamp": None, "cache": {}}
_listeners: list = []


def data_dir() -> Path:
    return Path(os.environ.get("OWNERSHIP_DATA_DIR") or PROJET / "data" / "ownership")


def stamp() -> tuple:
    """Change quand le dossier de données est remplacé (manifeste et fichiers du graphe)."""
    out = [str(data_dir())]
    for f in ("manifest.json", "graph/nodes.csv", "graph/edges.csv"):
        try:
            st = (data_dir() / f).stat()
            out.append((st.st_mtime_ns, st.st_size))
        except FileNotFoundError:
            out.append(None)
    return tuple(out)


def ready() -> bool:
    return (data_dir() / "graph" / "edges.csv").exists() and (data_dir() / "graph" / "nodes.csv").exists()


def documents_ready() -> bool:
    """L'index plein texte des documents (ask/docs.sqlite, 135 Mo, stocké avec Git LFS) est-il installé ?
    Sans lui, l'assistant répond quand même à partir du graphe, mais ne cherche pas dans les textes."""
    p = data_dir() / "ask" / "docs.sqlite"
    try:
        return p.stat().st_size > 1_000_000
    except FileNotFoundError:
        return False


def manifest() -> dict:
    try:
        return json.loads((data_dir() / "manifest.json").read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def store():
    """Le Store partagé (chargé à la première utilisation, rechargé si les données ont changé)."""
    s = stamp()
    if _state["store"] is not None and s == _state["stamp"]:
        return _state["store"]
    with _lock:
        if _state["store"] is None or s != _state["stamp"]:
            from ownership.engine.ask.store import Store
            st = Store(data_dir())
            if ready():
                st.edges, st.by_node, st.nodes          # charge le graphe tout de suite
            _state.update(store=st, stamp=s, cache={})
            for f in _listeners:
                f()
    return _state["store"]


def view_store():
    """Une vue par requête des données partagées (références de preuves propres, rien n'est gardé)."""
    return store().fork()


def on_reload(f) -> None:
    _listeners.append(f)


def cached(key: str, make):
    """Une valeur calculée une fois par version des données (listes de paires, de chocs, panel de cours)."""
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
        frames = [f for f in frames if len(f)]
        if not frames:
            return []
        s = pd.concat(frames, ignore_index=True)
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


def passthrough() -> list[dict]:
    """Part d'un choc transmise selon le type de lien (mesurée sur les événements passés)."""
    p = data_dir() / "contagion" / "passthrough.csv"
    if not p.exists():
        return []
    from ownership.engine.guide import KINDS_USED
    t = pd.read_csv(p).set_index("kind")
    return [{"tie": label, "kind": k, "passed_on": t.at[k, "passthrough_d0_5"], "first_day": t.at[k, "passthrough_d0"],
             "cases": t.at[k, "n"]} for k, label in KINDS_USED.items() if k in t.index]


def exposure(company: str, date: str | None, direction: str = "down", depth: int = 4, wmin: float = 0.002,
             days: int = 30) -> dict:
    """Recherche en profondeur autour d'une société (engine.contagion.analyse), en listes simples pour la page."""
    from ownership.engine.contagion.exposure import Exposure, analyse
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
