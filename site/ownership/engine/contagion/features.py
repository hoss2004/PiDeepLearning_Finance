"""Strength of each link and links over several steps, for every response of the event study (engine v2).

    python -m ownership.engine.contagion.features --out test4
        -> test4/contagion/response_features.csv.gz   one row per (shock, responding listed company) that is linked to the
           shocked company now, directly / through one intermediary (ownership.engine.contagion.links) or through a CHAIN of such links:
           own_pct_ab / own_pct_ba   largest stake in force: the shocked company (a) holds the responder (b) / b holds a
                                     (subsidiary_of / absorbed_by = 100 when no % is printed)
           holder_side               a_holds_b (the shock hits the parent: downstream) / b_holds_a (upstream) / both / ''
           n_board, n_holder         intermediaries on both boards / holding both at the same time (as in Links.of)
           hops, path                shortest chain of carrying links a -> ... -> b (1 = linked now; 2, 3 = through
                                     other listed companies), its kinds ("direct_ownership_major>shared_board")
           n_paths                   chains of that length
Carrying kinds = the kinds with a measurable pass-through in engine v1: direct_ownership_major, shared_board.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from ownership.engine.contagion.links import BOARD, Links, family

CARRY = ("direct_ownership_major", "shared_board")
MAX_HOPS = 3


def stakes(out: Path) -> dict:
    """(holder, held) -> largest % printed on a shareholder_of edge."""
    e = pd.read_csv(out / "graph" / "edges.csv", dtype=str, keep_default_na=False, usecols=["src", "dst", "type", "value", "unit"])
    e = e[(e.type == "shareholder_of") & e.unit.str.startswith("%")]
    v = pd.to_numeric(e.value, errors="coerce")
    e = e.assign(v=v)[(v > 0) & (v <= 100)]
    return e.groupby(["src", "dst"]).v.max().to_dict()


class Detail:
    """Pair details on a date (strength) and chains of carrying links (hops), on top of ownership.engine.contagion.links.Links."""

    def __init__(self, L: Links, pct: dict):
        self.L, self.pct = L, pct
        self._cache: dict = {}

    def carrying(self, a: str, date: str) -> dict[str, set]:
        key = (a, date)
        if key not in self._cache:
            self._cache[key] = {b: v["now"] & set(CARRY) for b, v in self.L.of(a, date).items() if v["now"] & set(CARRY)}
        return self._cache[key]

    def strength(self, a: str, date: str) -> dict[str, dict]:
        L, D, S = self.L, self.L._d, self.L._s
        out: dict[str, dict] = defaultdict(lambda: {"own_pct_ab": 0.0, "own_pct_ba": 0.0, "n_board": 0, "n_holder": 0})
        for i in L.d_by.get(a, ()):
            if not (D["start"][i] <= date <= D["end"][i]) or family(D["type"][i]) != "ownership":
                continue
            s, d, t = D["src"][i], D["dst"][i], D["type"][i]
            # holder -> held
            holder, held = (s, d) if t == "shareholder_of" else (d, s)
            p = self.pct.get((holder, held)) or (0.0 if t == "shareholder_of" else 100.0)   # no % printed: subsidiary = 100
            if holder == a:
                out[held]["own_pct_ab"] = max(out[held]["own_pct_ab"], p)
            else:
                out[holder]["own_pct_ba"] = max(out[holder]["own_pct_ba"], p)
        vias: dict = defaultdict(lambda: {"board": set(), "holder": set()})
        for i in L.s_by_dst.get(a, ()):
            via, ta = S["src"][i], S["type"][i]
            if ta not in BOARD and ta != "shareholder_of":
                continue
            n_now = len({S["dst"][j] for j in L.s_by_src[via] if S["type"][j] == ta and S["start"][j] <= date <= S["end"][j]})
            if n_now > 15:
                continue
            for j in L.s_by_src[via]:
                if S["dst"][j] == a or S["type"][j] != ta:
                    continue
                lo, hi = max(S["start"][i], S["start"][j]), min(S["end"][i], S["end"][j])
                if lo <= date <= hi:
                    vias[S["dst"][j]]["board" if ta in BOARD else "holder"].add(via)
        for b, v in vias.items():
            out[b]["n_board"], out[b]["n_holder"] = len(v["board"]), len(v["holder"])
        return dict(out)

    def chains(self, a: str, date: str, max_hops: int = MAX_HOPS) -> dict[str, tuple[int, str, int]]:
        """b -> (hops, kinds along one shortest chain, number of shortest chains) over carrying links in force."""
        best = {a: (0, "", 1)}
        frontier = [a]
        for h in range(1, max_hops + 1):
            nxt: dict[str, tuple[int, str, int]] = {}
            for u in frontier:
                for v, kinds in self.carrying(u, date).items():
                    if v in best:
                        continue
                    k = sorted(kinds)[0] if len(kinds) == 1 else "direct_ownership_major" if "direct_ownership_major" in kinds else sorted(kinds)[0]
                    path = (best[u][1] + ">" if best[u][1] else "") + k
                    if v in nxt:
                        nxt[v] = (h, nxt[v][1], nxt[v][2] + best[u][2])
                    else:
                        nxt[v] = (h, path, best[u][2])
            best.update(nxt)
            frontier = list(nxt)
            if not frontier:
                break
        best.pop(a)
        return best


def build(out: Path) -> pd.DataFrame:
    nodes = pd.read_csv(out / "graph" / "nodes.csv", dtype=str, keep_default_na=False, low_memory=False)
    from ownership.engine.contagion.panel import Panel
    P = Panel(out)
    listed = set(nodes[nodes.kind.isin(["listed", "delisted"])].node_id) & set(P.ids)
    det = Detail(Links(out, listed), stakes(out))
    rows = []
    for name in ("down", "up"):
        sh = pd.read_csv(out / "contagion" / f"shocks_{name}.csv")
        sh = sh[sh.security_id.isin(set(P.ids))].reset_index(drop=True)
        for ev, (a, date) in enumerate(zip(sh.security_id, sh.date.astype(str))):
            st = det.strength(a, date)
            ch = det.chains(a, date)
            for b in set(st) | set(ch):
                s = st.get(b, {"own_pct_ab": 0.0, "own_pct_ba": 0.0, "n_board": 0, "n_holder": 0})
                h = ch.get(b, (0, "", 0))
                side = ("both" if s["own_pct_ab"] and s["own_pct_ba"] else "a_holds_b" if s["own_pct_ab"]
                        else "b_holds_a" if s["own_pct_ba"] else "")
                rows.append({"dirn": name, "event": ev, "a": a, "b": b, "date": date, **s, "holder_side": side,
                             "hops": h[0], "path": h[1], "n_paths": h[2]})
    d = pd.DataFrame(rows)
    d.to_csv(out / "contagion" / "response_features.csv.gz", index=False)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="test4")
    a = ap.parse_args()
    d = build(Path(a.out))
    print(f"{len(d):,} linked pairs; hops: {d.hops.value_counts().sort_index().to_dict()}")
    print("holder side:", d.holder_side.value_counts().to_dict())
    print("n_board:", d.n_board.clip(upper=4).value_counts().sort_index().to_dict())
    print("paths (2 hops):", d[d.hops == 2].path.value_counts().to_dict())


if __name__ == "__main__":
    main()
