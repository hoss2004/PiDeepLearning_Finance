"""Deep search around one company: which other companies' troubles can reach it, through how many steps, how strongly,
and which of them are in trouble now.

    python -m ownership.engine.contagion.exposure --out test4 --company SFBT [--date 2026-11-13] [--direction down] [--depth 4]
                                 [--min 0.002] [--days 30]
        -> printed report + test4/contagion/exposure/<id>_<date>.csv

1. Listed companies: a search outward from A over the links in force on the date (dated graph, ownership.engine.contagion.links) whose
   kind has a measured pass-through in engine v2 (passthrough.csv: |t| >= 2, for the direction asked). The weight of a
   chain = product of the pass-through of each step (a 10 % drop at a source 2 steps away through two controlled stakes
   ~ 0.17 x 0.17 = 3 % of it at A); the best chain per source is kept, chains below --min dropped, up to --depth steps.
   One step = measured; 2+ steps = the product, NOT measured one by one (the event study finds 2-4 % on average for
   chains of 2-3 steps, unstable between periods: report ch. 12).
2. For every source: its own abnormal move over the last 6 trading days, the largest 6-day move in the last --days days,
   price shocks found by the event study in that window and their cause (second LLM pass), and the expected effect on A
   (weight x the source's move; only for sources whose move is unusual, |z| >= 2, or that had a shock).
3. Unlisted companies tied to A (subsidiaries, holders, lenders, suppliers, guarantees...): closure / insolvency dates from
   JORT and the RNE. Their price effect cannot be measured (no price); listed for a human to judge.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ownership.engine.contagion.engine import resolve, v2_kinds
from ownership.engine.contagion.features import Detail, stakes
from ownership.engine.contagion.links import Links
from ownership.engine.contagion.panel import Panel

SKIP_UNLISTED = {"market_service_for", "court_officer_of", "creditor_in_court", "insider_of", "threshold_crossing",
                 "acts_in_concert_with"}


class Exposure:
    def __init__(self, out: Path):
        self.out = out
        self.P = Panel(out)
        self.nodes = pd.read_csv(out / "graph" / "nodes.csv", dtype=str, keep_default_na=False, low_memory=False)
        self.name = dict(zip(self.nodes.node_id, self.nodes.name))
        listed = set(self.nodes[self.nodes.kind.isin(["listed", "delisted"])].node_id) & set(self.P.ids)
        self.L = Links(out, listed)
        self.det = Detail(self.L, stakes(out))
        pt = pd.read_csv(out / "contagion" / "passthrough.csv").set_index("kind")
        if "direct_ownership_control" not in pt.index:
            raise ValueError("passthrough.csv is from engine v1: run python -m ownership.engine.contagion.features, then ownership.engine.contagion.engine fit")
        self.pt = pt[pt.usable]

    def steps(self, u: str, date: str, sign: float) -> dict[str, tuple[str, float]]:
        """Neighbours of u on the date with a usable kind: v -> (kind, pass-through) (strongest kind of the pair)."""
        st = self.det.strength(u, date)
        out = {}
        for v, k in self.L.of(u, date).items():
            if not k["now"]:
                continue
            ks = [x for x in v2_kinds(k["now"], st.get(v, {}), sign) if x in self.pt.index]
            if ks:
                best = max(ks, key=lambda x: self.pt.loc[x, "passthrough_d0_5"])
                out[v] = (best, float(self.pt.loc[best, "passthrough_d0_5"]))
        return out

    def search(self, a: str, date: str, sign: float, depth: int, wmin: float) -> pd.DataFrame:
        best = {a: (1.0, [a], [])}
        frontier = {a}
        for _ in range(depth):
            nxt = set()
            for u in frontier:
                w_u, path_u, kinds_u = best[u]
                for v, (k, c) in self.steps(u, date, sign).items():
                    w = w_u * c
                    if w < wmin or v in path_u or (v in best and best[v][0] >= w):
                        continue
                    best[v] = (w, path_u + [v], kinds_u + [k])
                    nxt.add(v)
            frontier = nxt
            if not frontier:
                break
        rows = [{"source": v, "source_name": self.name.get(v, v), "steps": len(p) - 1, "weight": w,
                 "chain": " <- ".join(self.name.get(x, x) for x in reversed(p)), "kinds": " <- ".join(reversed(k)),
                 "measured": len(p) == 2, "path": list(reversed(p)), "kind_list": list(reversed(k))}
                for v, (w, p, k) in best.items() if v != a]
        return pd.DataFrame(rows).sort_values("weight", ascending=False) if rows else pd.DataFrame(rows)

    def recent(self, sid: str, date: str, days: int, sign: float = 0.0) -> dict:
        P = self.P
        j = P.col.get(sid)
        rows = np.searchsorted(P.dates, date, side="right") - 1
        if j is None or rows < 0:
            return {}
        res = P.abnormal(j, int(rows), win=(-days + 1, 0))
        if res is None:
            return {}
        ar, sig, _ = res
        ar = np.nan_to_num(ar)
        six = np.convolve(ar, np.ones(6), mode="valid") if len(ar) >= 6 else np.array([ar.sum()])
        k = int(np.argmax(np.abs(six)))
        s6 = sig * np.sqrt(6) if sig and sig > 0 else np.nan
        kd = int(np.argmax(sign * six)) if sign else k        # largest 6-day move in the direction asked
        return {"last_date": str(P.dates[rows]), "move_6d": float(six[-1]), "z_6d": float(six[-1] / s6) if s6 else np.nan,
                "max_move_6d": float(six[k]), "max_z_6d": float(six[k] / s6) if s6 else np.nan,
                "max_move_end": str(P.dates[rows - (len(six) - 1 - k)]),
                "dir_move_6d": float(six[kd]), "dir_z_6d": float(six[kd] / s6) if s6 else np.nan,
                "dir_move_end": str(P.dates[rows - (len(six) - 1 - kd)])}

    def shocks(self, date: str, days: int) -> pd.DataFrame:
        frames = [pd.read_csv(self.out / "contagion" / f"shocks_{d}.csv").assign(dirn=d) for d in ("down", "up")]
        sh = pd.concat(frames)
        lo = (pd.Timestamp(date) - pd.Timedelta(days=int(days * 1.5))).strftime("%Y-%m-%d")
        sh = sh[(sh.date > lo) & (sh.date <= date)].copy()
        sh["shock_id"] = sh.dirn + ":" + sh.security_id + ":" + sh.date
        p = self.out / "contagion" / "shock_causes.csv"
        if p.exists() and len(sh):
            c = pd.read_csv(p, dtype=str, keep_default_na=False)
            c = c[c.verified == "1"].set_index("shock_id")
            sh["cause"] = sh.shock_id.map(c.cause).fillna("")
            sh["summary"] = sh.shock_id.map(c.summary).fillna("")
        return sh

    def unlisted(self, a: str, date: str) -> pd.DataFrame:
        p = pd.read_csv(self.out / "graph" / "edge_periods.csv", dtype=str, keep_default_na=False)
        p = p[((p.src == a) | (p.dst == a)) & ~p.type.isin(SKIP_UNLISTED)]
        p = p.assign(other=np.where(p.src == a, p.dst, p.src))
        listed = set(self.L.listed)
        p = p[~p.other.isin(listed) & ~p.other.str.startswith(("PERSON:", "FUND:"))]
        n = self.nodes.set_index("node_id")
        rows = []
        for o, g in p.groupby("other"):
            info = n.loc[o] if o in n.index else None
            rows.append({"company": self.name.get(o, o), "id": o,
                         "links": ", ".join(sorted({f"{t} ({'A ->' if s == a else '<- A'})" for t, s in zip(g.type, g.src)})),
                         "in_force": any(s.status == "current" or (s["from"] or s.first_seen) <= date <= (s["to"] or "9999") for _, s in g.iterrows()),
                         "closure": "" if info is None else f"{info.closure_stage} {info.closure_date}".strip(),
                         "insolvency": "" if info is None else info.insolvency_date})
        d = pd.DataFrame(rows)
        if len(d):
            d["trouble"] = (d.closure != "") | (d.insolvency != "")
            d = d.sort_values(["trouble", "in_force"], ascending=False)
        return d


def analyse(E: Exposure, company: str, date: str, direction: str, depth: int, wmin: float, days: int) -> dict:
    """Deep search around one company: every listed company whose move can reach it (chains of ties with a measured
    pass-through), which of them are moving now in the direction asked, the expected effect, and the unlisted companies
    tied to it with a closure / insolvency notice."""
    a = resolve(E.out, company)
    sign = -1.0 if direction == "down" else 1.0
    src = E.search(a, date, sign, depth, wmin)
    sh = E.shocks(date, days)
    sh = sh[sh.dirn == direction] if len(sh) else sh
    blank = {"last_date": "", "move_6d": np.nan, "z_6d": np.nan, "max_move_6d": np.nan, "max_z_6d": np.nan,
             "max_move_end": "", "dir_move_6d": np.nan, "dir_z_6d": np.nan, "dir_move_end": ""}   # history too short
    rows = []
    for x in src.itertuples() if len(src) else []:
        rc = {**blank, **E.recent(x.source, date, days, sign)}
        s = sh[sh.security_id == x.source] if len(sh) else sh
        causes = s["cause"] if "cause" in s else pd.Series([""] * len(s), index=s.index)
        shocks = [{"date": d, "move": float(m), "cause": c} for d, m, c in zip(s.date, s.move, causes)] if len(s) else []
        moving = sign * rc["dir_move_6d"] > 0 and abs(rc["dir_z_6d"]) >= 2
        # the move that can pass on: the largest 6-day move in the direction asked, or a price shock in that direction
        # (the larger); never a move the other way (a rise does not make a fall elsewhere)
        cands = [m for m in [rc["dir_move_6d"]] + [t["move"] for t in shocks] if m == m and sign * m > 0]
        move = max(cands, key=abs) if cands else np.nan
        trouble = bool(shocks) or moving
        rows.append({**x._asdict(), **rc, "shock_list": shocks,
                     "shocks": "; ".join(f"{t['date']} {t['move']:+.1%} (cause: {t['cause'] or 'not read'})" for t in shocks),
                     "cause_summary": "; ".join(t for t in (s["summary"] if "summary" in s else []) if t),
                     "in_trouble": trouble, "move_passing_on": move if trouble else np.nan,
                     "expected_effect_on_A": x.weight * move if trouble and move == move else np.nan})
    d = pd.DataFrame(rows).drop(columns=["Index"], errors="ignore")
    hot = d[d.in_trouble] if len(d) else d
    return {"id": a, "company": E.name.get(a, a), "date": date, "direction": direction, "sign": sign, "depth": depth,
            "wmin": wmin, "days": days, "passthrough": dict(E.pt.passthrough_d0_5), "own": E.recent(a, date, days, sign),
            "sources": d, "moving": hot.sort_values("expected_effect_on_A", key=lambda s: -s.abs()) if len(hot) else hot,
            "total": float(hot.expected_effect_on_A.sum()) if len(hot) else 0.0, "unlisted": E.unlisted(a, date)}


def report(E: Exposure, company: str, date: str, direction: str, depth: int, wmin: float, days: int) -> list[str]:
    r0 = analyse(E, company, date, direction, depth, wmin, days)
    a, d, u, sign = r0["id"], r0["sources"], r0["unlisted"], r0["sign"]
    lines = [f"Exposure of {r0['company']} ({a}) on {date}: {direction} moves of linked companies, up to {depth} steps, "
             f"chains >= {wmin:.1%}",
             "pass-through per step (engine v2): " + ", ".join(f"{k} {v:.3f}" for k, v in r0["passthrough"].items())]
    own = r0["own"]
    if own:
        lines.append(f"{r0['company']} itself: last 6 days {own['move_6d']:+.1%} (z {own['z_6d']:+.1f}); "
                     f"largest 6-day move in {days} days {own['max_move_6d']:+.1%} ending {own['max_move_end']}")
    if len(d):
        lines.append(f"\n{len(d)} listed companies can reach it ({(d.steps == 1).sum()} directly, "
                     f"{(d.steps > 1).sum()} through other listed companies):")
        for r in d.head(25).itertuples():
            lines.append(f"  {r.weight:6.2%}  {r.chain}   [{r.kinds}]{'' if r.measured else '  (chain: not measured)'}")
        hot = r0["moving"]
        lines.append(f"\nMoving now ({'falling' if sign < 0 else 'rising'}: 6-day move with |z| >= 2 or a price shock in the last "
                     f"{days} days): {len(hot)}")
        for r in hot.itertuples():
            lines.append(f"  {r.source_name}: largest 6-day {'fall' if sign < 0 else 'rise'} {r.dir_move_6d:+.1%} (z {r.dir_z_6d:+.1f}) "
                         f"ending {r.dir_move_end}{'; shocks ' + r.shocks if r.shocks else ''} -> expected at A "
                         f"{r.expected_effect_on_A:+.2%} (weight {r.weight:.2%}, {r.steps} step{'s' if r.steps > 1 else ''})")
            if r.cause_summary:
                lines.append(f"      cause: {r.cause_summary[:200]}")
        lines.append(f"  sum of expected effects on A: {r0['total']:+.2%} (upper bound: chains through the same company overlap)")
    else:
        lines.append("\nno listed company reaches it through a link with a measured pass-through")
    dest = E.out / "contagion" / "exposure"
    dest.mkdir(parents=True, exist_ok=True)
    tag = a.replace(":", "_").replace(" ", "_")
    if len(d):
        d.drop(columns=["shock_list", "path", "kind_list"], errors="ignore").to_csv(dest / f"{tag}_{date}_{direction}.csv", index=False)
    if len(u):
        u.to_csv(dest / f"{tag}_{date}_unlisted.csv", index=False)
    if len(u):
        t = u[u.trouble]
        lines.append(f"\nUnlisted companies tied to it: {len(u)} ({int(u.in_force.sum())} in force on the date); with a closure / "
                     f"insolvency notice: {len(t)} (price effect not measurable)")
        for r in t.head(15).itertuples():
            lines.append(f"  {r.company}: {r.links}; {r.closure} {('insolvency ' + r.insolvency) if r.insolvency else ''}".rstrip())
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="test4")
    ap.add_argument("--company", required=True)
    ap.add_argument("--date", default=None, help="default: last day of the price panel")
    ap.add_argument("--direction", choices=["down", "up"], default="down")
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--min", type=float, default=0.002, help="drop chains whose weight is below this (0.002 = 0.2 %%)")
    ap.add_argument("--days", type=int, default=30, help="look-back for troubles at the sources (trading days)")
    a = ap.parse_args()
    E = Exposure(Path(a.out))
    date = a.date or str(E.P.dates[-1])
    print("\n".join(report(E, a.company, date, a.direction, a.depth, a.min, a.days)))


if __name__ == "__main__":
    main()
