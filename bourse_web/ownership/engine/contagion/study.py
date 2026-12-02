"""Event study: does a shock to one company show in the companies linked to it at that time, and how fast?

    python -m ownership.engine.contagion.study --out test4      -> test4/contagion/{shocks,responses,summary,paths}.csv, summary.txt

Shocks
  price_down / price_up  a listed share's own move: excess return over TUNINDEX on a traded day <= -3 sigma and <= -3 %
                         (>= +3 sigma, >= +3 % for up), or over 3 days <= -3 sigma*sqrt(3) and <= -6 % (daily price limits
                         spread big moves over several days); sigma = excess-return std of the 250 days before (traded days,
                         >= 60). Kept: the share traded on >= 40 % of those days; one shock per share per 40 trading days;
                         not on market-wide days (>= 15 % of the traded shares moving 2 sigma the same way that day).
  insolvency             JORT bankruptcy / restructuring notice of a company (nodes.insolvency_date) linked to listed ones at
                         that date; day 0 = first trading day from the notice date.
Responses
  For every listed share B with a price row on day 0 and a market model (alpha, beta on the traded days of [-260, -21]):
  abnormal returns over [-10, +20], CAR windows pre [-10,-1], d0 [0], d1_5 [1,5], d6_20 [6,20], d0_20 [0,20]; abnormal
  log volume [0,5] in sigmas. Groups: linked now (by kind), linked only in the past (ended) or only later (placebos), not
  linked. Contagion of a linked B = its CAR minus the mean CAR of the unlinked shares of B's sector on the same event (all
  unlinked shares when the sector has none). Event-clustered bootstrap (2,000 draws) for the means.
Timing: B's next own publication after day 0 (quarterly indicators, half-year / annual statements; disclosure_calendar
best_published) -> how much of the response comes before B publishes anything.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from ownership.engine.contagion.links import Links
from ownership.engine.contagion.panel import Panel

WIN = (-10, 20)
WINDOWS = {"pre": (-10, -1), "d0": (0, 0), "d1_5": (1, 5), "d6_20": (6, 20), "d0_20": (0, 20)}
Z, MIN_MOVE, Z3, MIN_MOVE3 = 3.0, 0.03, 3.0, 0.06
DECLUSTER, MARKET_WIDE, MIN_TRADED = 40, 0.15, 0.40


def detect_shocks(P: Panel, direction: int) -> pd.DataFrame:
    """Own price shocks (direction -1 down, +1 up) -> rows (security_id, row, date, move, z, days)."""
    E = P.R - P.M[:, None]
    Et = pd.DataFrame(np.where(P.T, E, np.nan))
    sd = Et.rolling(250, min_periods=60).std().shift(21).to_numpy()
    liq = pd.DataFrame(P.T.astype(float)).rolling(250, min_periods=120).mean().shift(21).to_numpy()
    e3 = pd.DataFrame(np.nan_to_num(E)).rolling(3).sum().shift(-2).to_numpy()   # days t, t+1, t+2
    s = direction
    one = P.T & (s * E >= Z * sd) & (s * E >= MIN_MOVE)
    three = P.T & (s * e3 >= Z3 * sd * np.sqrt(3)) & (s * e3 >= MIN_MOVE3) & (s * E > 0)
    hit = (one | three) & (liq >= MIN_TRADED)
    # market-wide days: many shares moving 2 sigma the same way
    wide = np.nansum(P.T & (s * E >= 2 * sd), axis=1) / np.maximum(P.T.sum(axis=1), 1) >= MARKET_WIDE
    hit &= ~wide[:, None]
    rows = []
    for j in range(hit.shape[1]):
        last = -10 ** 9
        for t in np.flatnonzero(hit[:, j]):
            if t - last < DECLUSTER:
                continue
            last = t
            av = P.abnormal_volume(j, t, win=(0, 0)) if t + WIN[1] < len(P.dates) else None
            rows.append({"security_id": P.ids[j], "row": t, "date": P.dates[t], "move": float(E[t, j]),
                         "vol_z": float(av[0]) if av is not None else np.nan,
                         "move3": float(e3[t, j]), "z": float(E[t, j] / sd[t, j]) if sd[t, j] > 0 else np.nan,
                         "kind": "price_down" if s < 0 else "price_up"})
    return pd.DataFrame(rows)


def insolvency_events(out: Path, P: Panel, listed: set[str]) -> pd.DataFrame:
    n = pd.read_csv(out / "graph" / "nodes.csv", dtype=str, keep_default_na=False, low_memory=False)
    n = n[(n.insolvency_date.str.match(r"\d{4}-\d{2}-\d{2}")) & ~n.node_id.isin(listed)]
    rows = []
    for r in n.itertuples():
        t = np.searchsorted(P.dates, r.insolvency_date[:10])
        if 260 <= t < len(P.dates) - WIN[1] - 1:
            rows.append({"security_id": r.node_id, "row": int(t), "date": P.dates[t], "move": np.nan, "move3": np.nan,
                         "z": np.nan, "kind": "insolvency", "name": r.name})
    return pd.DataFrame(rows)


def unlisted_links(out: Path, nodes_ins: set[str], listed: set[str]) -> pd.DataFrame:
    """Spells between an insolvent company and a listed one (any kind, also court claims of a listed bank)."""
    p = pd.read_csv(out / "graph" / "edge_periods.csv", dtype=str, keep_default_na=False)
    m = (p.src.isin(nodes_ins) & p.dst.isin(listed)) | (p.dst.isin(nodes_ins) & p.src.isin(listed))
    return p[m & ~p.type.isin(["market_service_for", "court_officer_of"])]


def responses(P: Panel, shocks: pd.DataFrame, L: Links, sector: dict, ins_links: pd.DataFrame | None = None) -> tuple[pd.DataFrame, np.ndarray]:
    rows, paths = [], []
    span = np.arange(WIN[0], WIN[1] + 1)
    ins_by = defaultdict(list)
    if ins_links is not None and len(ins_links):
        for r in ins_links.itertuples():
            a, b = (r.src, r.dst) if r.src not in L.listed else (r.dst, r.src)
            ins_by[a].append((b, r.type, r.first_seen, r.last_seen, r.to, r.status))
    for ev_i, e in enumerate(shocks.itertuples()):
        t0, date = int(e.row), str(e.date)
        if e.kind == "insolvency":
            linked = defaultdict(lambda: {"now": set(), "past": set(), "future": set()})
            for b, typ, first, last, to, st in ins_by.get(e.security_id, ()):
                k = "insolvent_" + ("creditor" if typ in ("creditor_in_court", "creditor_of", "lender_to", "guarantor_of")
                                    else "ownership" if typ in ("shareholder_of", "subsidiary_of") else "other")
                # the tie existed before the notice (a bank suing after the insolvency is still exposed)
                (linked[b]["now"] if first <= date or typ == "creditor_in_court" else linked[b]["future"]).add(k)
            linked = dict(linked)
        else:
            linked = L.of(e.security_id, date)
        ja = P.col.get(e.security_id)
        for b in P.ids:
            if b == e.security_id:
                continue
            j = P.col[b]
            if not P.listed_on[t0, j]:
                continue
            res = P.abnormal(j, t0, win=WIN)
            if res is None:
                continue
            ar, sig, n_est = res
            if np.isnan(ar).mean() > 0.3:
                continue
            ar = np.nan_to_num(ar)
            av = P.abnormal_volume(j, t0, win=WIN)
            lk = linked.get(b, {"now": set(), "past": set(), "future": set()})
            group = "now" if lk["now"] else "past" if lk["past"] else "future" if lk["future"] else "none"
            row = {"event": ev_i, "shock_kind": e.kind, "shock_id": e.security_id, "date": date, "b": b,
                   "shock_move": e.move if e.kind != "insolvency" else np.nan, "shock_vol_z": getattr(e, "vol_z", np.nan),
                   "sector": sector.get(b, ""), "group": group, "kinds": "+".join(sorted(lk["now"] or lk["past"] or lk["future"])),
                   "sigma": sig, "traded_share": float(P.T[t0 - 260:t0 - 20, j].mean())}
            for w, (a0, a1) in WINDOWS.items():
                row["car_" + w] = float(ar[a0 - WIN[0]:a1 - WIN[0] + 1].sum())
            row["vol_d0_5"] = float(np.nanmean(av[-WIN[0]:-WIN[0] + 6])) if av is not None else np.nan
            rows.append(row)
            if group != "none" or True:
                paths.append(ar)
    return pd.DataFrame(rows), np.array(paths)


def boot_mean(x: np.ndarray, cluster: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean with an event-clustered bootstrap 95 % interval."""
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    cl = pd.Series(x).groupby(cluster)
    sums, cnts = cl.sum().to_numpy(), cl.size().to_numpy()
    k = len(sums)
    idx = rng.integers(0, k, size=(n, k))
    bs = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    return float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def contagion_table(r: pd.DataFrame, paths: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Linked responses minus the same event's unlinked shares of the same sector."""
    r = r.copy()
    r["_i"] = range(len(r))
    none = r[r.group == "none"]
    ctrl = none.groupby(["event", "sector"])[[c for c in r if c.startswith("car_")] + ["vol_d0_5"]].mean()
    ctrl_all = none.groupby("event")[[c for c in r if c.startswith("car_")] + ["vol_d0_5"]].mean()
    path_ctrl_s = {k: paths[g._i.to_numpy()].mean(axis=0) for k, g in none.groupby(["event", "sector"])}
    path_ctrl_a = {k: paths[g._i.to_numpy()].mean(axis=0) for k, g in none.groupby("event")}
    lk = r[r.group != "none"].copy()
    for c in [c for c in r if c.startswith("car_")] + ["vol_d0_5"]:
        cs = [ctrl[c].get((e, s), np.nan) if s else np.nan for e, s in zip(lk.event, lk.sector)]
        ca = lk.event.map(ctrl_all[c])
        lk["x_" + c] = lk[c] - pd.Series(cs, index=lk.index).fillna(ca)
    xp = []
    for e, s, i in zip(lk.event, lk.sector, lk._i):
        base = path_ctrl_s.get((e, s)) if s else None
        base = base if base is not None else path_ctrl_a.get(e, np.zeros(paths.shape[1]))
        xp.append(paths[i] - base)
    return lk, np.array(xp)


def summarize(lk: pd.DataFrame, xp: np.ndarray, title: str) -> tuple[list[str], pd.DataFrame, pd.DataFrame]:
    lines = [f"== {title}: {lk.event.nunique()} events, {len(lk)} linked responses"]
    rows, prow = [], []
    groups = [("all linked now", lk.group == "now")]
    for k in sorted({x for ks in lk[lk.group == "now"].kinds for x in ks.split("+") if x}):
        groups.append((k, (lk.group == "now") & lk.kinds.str.split("+").map(lambda s, k=k: k in s)))
    groups += [("placebo: linked only before (ended)", lk.group == "past"),
               ("placebo: linked only later", lk.group == "future")]
    for name, m in groups:
        g = lk[m]
        if len(g) < 10:
            continue
        rec = {"group": name, "n": len(g), "events": g.event.nunique()}
        txt = []
        for w in ["pre", "d0", "d1_5", "d6_20", "d0_20"]:
            mu, lo, hi = boot_mean(g["x_car_" + w].to_numpy(), g.event.to_numpy())
            rec.update({w: mu, w + "_lo": lo, w + "_hi": hi})
            star = "*" if (lo > 0 or hi < 0) else " "
            txt.append(f"{w} {100 * mu:+6.2f}%{star}")
        mu, lo, hi = boot_mean(g.x_vol_d0_5.dropna().to_numpy(), g.dropna(subset=["x_vol_d0_5"]).event.to_numpy())
        rec.update({"vol": mu, "vol_lo": lo, "vol_hi": hi})
        lines.append(f"  {name:38} n={len(g):6} ev={g.event.nunique():5}  " + "  ".join(txt) + f"  vol {mu:+.2f}sd")
        rows.append(rec)
        cum = np.cumsum(xp[m.to_numpy()], axis=1).mean(axis=0)
        prow.append({"group": name, **{f"d{d}": float(v) for d, v in zip(range(WIN[0], WIN[1] + 1), np.cumsum(xp[m.to_numpy()].mean(axis=0)))}})
    lines.append("  (* = event-clustered bootstrap 95 % interval excludes 0; contagion = linked CAR minus same-sector unlinked)")
    return lines, pd.DataFrame(rows), pd.DataFrame(prow)


def publication_timing(out: Path, lk: pd.DataFrame, P: Panel) -> list[str]:
    dc = pd.read_csv(out / "bvmt" / "disclosure_calendar.csv", dtype=str, keep_default_na=False)
    dc = dc[dc.doc_type.isin(["quarterly_indicators", "annual_fs", "half_year_fs", "fs"]) & (dc.security_id != "")]
    pub = dc.groupby("security_id").best_published.agg(lambda x: sorted(d for d in x if d))
    days = []
    for b, d in zip(lk.b, lk.date):
        ds = pub.get(b, [])
        i = np.searchsorted(ds, d, side="right") if len(ds) else 0
        nxt = ds[i] if i < len(ds) else ""
        days.append(int(np.searchsorted(P.dates, nxt) - np.searchsorted(P.dates, d)) if nxt else np.nan)
    lk["next_pub_days"] = days
    now = lk.dropna(subset=["next_pub_days"])
    lines = [f"  next own publication of the linked company after day 0: median {now.next_pub_days.median():.0f} trading days "
             f"(IQR {now.next_pub_days.quantile(.25):.0f}-{now.next_pub_days.quantile(.75):.0f}); "
             f"{(now.next_pub_days > 20).mean():.0%} publish after day 20, i.e. the whole 20-day response comes before"]
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="test4")
    a = ap.parse_args()
    out = Path(a.out)
    res = out / "contagion"
    res.mkdir(parents=True, exist_ok=True)
    P = Panel(out)
    nodes = pd.read_csv(out / "graph" / "nodes.csv", dtype=str, keep_default_na=False, low_memory=False)
    listed = set(nodes[nodes.kind.isin(["listed", "delisted"])].node_id) & set(P.ids)
    sector = dict(zip(nodes.node_id, nodes.sector))
    L = Links(out, listed)
    report = [f"panel: {len(P.dates)} days {P.dates[0]}..{P.dates[-1]}, {len(P.ids)} securities, {len(listed)} in the graph"]
    allr, allx = [], []
    for direction in (-1, 1):
        sh = detect_shocks(P, direction)
        sh = sh[sh.security_id.isin(listed)].reset_index(drop=True)
        sh.to_csv(res / f"shocks_{'down' if direction < 0 else 'up'}.csv", index=False)
        r, paths = responses(P, sh, L, sector)
        name = "price_down" if direction < 0 else "price_up"
        lines, tab, path = fe_summary(r, paths, f"own price shocks {'DOWN' if direction < 0 else 'UP'} ({len(sh)} shocks)")
        report += lines + publication_timing(out, r[r.group == "now"].copy(), P)
        allr.append(tab.assign(shock=name))
        allx.append(path.assign(shock=name))
        r.to_csv(res / f"responses_{name}.csv.gz", index=False)
        np.save(res / f"_paths_{name}.npy", paths)
    # both directions together, responses signed by the shock's direction (+ = moves the same way as the shocked share)
    rd = pd.read_csv(res / "responses_price_down.csv.gz", keep_default_na=False, na_values=[""])
    ru = pd.read_csv(res / "responses_price_up.csv.gz", keep_default_na=False, na_values=[""])
    pd_ = np.load(res / "_paths_price_down.npy")
    pu_ = np.load(res / "_paths_price_up.npy")
    ru = ru.assign(event=ru.event + rd.event.max() + 1)
    for c in [c for c in rd if c.startswith("car_")] + ["vol_d0_5"]:
        if c.startswith("car_"):
            rd[c] = -rd[c]
    sig = pd.concat([rd, ru], ignore_index=True).fillna({"kinds": ""})
    spaths = np.vstack([-pd_, pu_])
    for label, m in (("all own price shocks, signed", np.ones(len(sig), bool)),
                     ("informative shocks only (shock-day volume >= +1 sd), signed", (sig.shock_vol_z >= 1).to_numpy())):
        lines, tab, path = fe_summary(sig[m].reset_index(drop=True), spaths[m], label)
        report += lines
        allr.append(tab.assign(shock=label.split(",")[0].split(" (")[0]))
        allx.append(path.assign(shock=label.split(",")[0].split(" (")[0]))
    kind_paths(sig, spaths).to_csv(res / "paths_by_kind.csv", index=False)
    ins = insolvency_events(out, P, listed)
    il = unlisted_links(out, set(ins.security_id), listed) if len(ins) else None
    if il is not None and len(il):
        ins = ins[ins.security_id.isin(set(il.src) | set(il.dst))].reset_index(drop=True)
        r, paths = responses(P, ins, L, sector, il)
        lines, tab, path = fe_summary(r, paths, f"JORT insolvency of a linked unlisted company ({len(ins)} events)")
        report += lines
        allr.append(tab.assign(shock="insolvency"))
        allx.append(path.assign(shock="insolvency"))
        r.to_csv(res / "responses_insolvency.csv.gz", index=False)
    pd.concat(allr).to_csv(res / "summary.csv", index=False)
    pd.concat(allx).to_csv(res / "paths.csv", index=False)
    (res / "summary.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))



# ---------------------------------------------------------------- two-way fixed effects (replaces the sector difference)
def demean2(cols: np.ndarray, g1: np.ndarray, g2: np.ndarray, tol: float = 1e-9, it: int = 200) -> np.ndarray:
    """Remove event and responding-company means (alternating projections, unbalanced panel)."""
    x = cols.astype(float).copy()
    for _ in range(it):
        prev = x.copy()
        for g in (g1, g2):
            cnt = np.bincount(g)
            for k in range(x.shape[1]):
                x[:, k] -= (np.bincount(g, weights=x[:, k]) / np.maximum(cnt, 1))[g]
        if np.abs(x - prev).max() < tol:
            break
    return x


def fe_regression(r: pd.DataFrame, ys: list[str], dummies: list[str]) -> pd.DataFrame:
    """y = event FE + company FE + sum b_k * dummy_k ; event-clustered standard errors."""
    g1 = pd.factorize(r.event)[0]
    g2 = pd.factorize(r.b)[0]
    X = r[dummies].to_numpy(dtype=float)
    keep = X.std(axis=0) > 0
    X, names = X[:, keep], [d for d, k in zip(dummies, keep) if k]
    Xd = demean2(X, g1, g2)
    out = []
    XtX_inv = np.linalg.pinv(Xd.T @ Xd)
    for y in ys:
        yd = demean2(r[[y]].to_numpy(dtype=float), g1, g2)[:, 0]
        b = XtX_inv @ Xd.T @ yd
        u = yd - Xd @ b
        meat = np.zeros((len(names), len(names)))
        S = pd.DataFrame(Xd * u[:, None]).groupby(g1).sum().to_numpy()
        meat = S.T @ S
        G = len(np.unique(g1))
        V = XtX_inv @ meat @ XtX_inv * G / max(G - 1, 1)
        se = np.sqrt(np.diag(V))
        for n_, bb, s in zip(names, b, se):
            out.append({"y": y, "term": n_, "coef": bb, "se": s, "t": bb / s if s > 0 else np.nan,
                        "n": int(r[n_].sum())})
    return pd.DataFrame(out)


def fe_design(r: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    r = r.copy()
    kinds = sorted({k for ks in r[r.group == "now"].kinds for k in ks.split("+") if k})
    for k in kinds:
        r["now:" + k] = ((r.group == "now") & r.kinds.str.split("+").map(lambda s, k=k: k in s)).astype(int)
    r["placebo:ended"] = (r.group == "past").astype(int)
    r["placebo:later"] = (r.group == "future").astype(int)
    r["any_now"] = (r.group == "now").astype(int)
    return r, ["now:" + k for k in kinds] + ["placebo:ended", "placebo:later"]


def fe_summary(r: pd.DataFrame, paths: np.ndarray, title: str) -> tuple[list[str], pd.DataFrame, pd.DataFrame]:
    r, terms = fe_design(r)
    r["_row"] = range(len(r))                          # row of the AR path of each response
    ys = ["car_" + w for w in WINDOWS] + ["vol_d0_5"]
    r = r.dropna(subset=["vol_d0_5"]).reset_index(drop=True) if r.vol_d0_5.isna().mean() < 0.05 else r
    by_kind = fe_regression(r, ys, terms)
    pooled = fe_regression(r, ys, ["any_now", "placebo:ended", "placebo:later"])
    lines = [f"== {title}: {r.event.nunique()} events, {len(r)} responses ({int(r.any_now.sum())} linked now)",
             "   coefficient = abnormal return of a linked company beyond its own and the event's usual move (two-way FE,",
             "   event-clustered t in brackets)"]
    tab = pd.concat([pooled.assign(model="pooled"), by_kind.assign(model="by_kind")])
    for model, t in (("pooled", pooled), ("by_kind", by_kind)):
        for term, g in t.groupby("term", sort=False):
            if model == "by_kind" and term.startswith("placebo"):
                continue
            g = g.set_index("y")
            cells = [f"{w} {100 * g.coef['car_' + w]:+6.2f}% [{g.t['car_' + w]:+5.1f}]" for w in WINDOWS]
            lines.append(f"  {term:32} n={int(g.n.iloc[0]):6}  " + "  ".join(cells) + f"  vol {g.coef['vol_d0_5']:+.2f}sd [{g.t['vol_d0_5']:+.1f}]")
    # day-by-day cumulative path of the pooled linked effect
    pr = []
    for d in range(paths.shape[1]):
        r["ar"] = paths[r["_row"].to_numpy(), d]
        c = fe_regression(r, ["ar"], ["any_now", "placebo:ended", "placebo:later"])
        pr.append({"day": WIN[0] + d, **{row.term: row.coef for row in c.itertuples()},
                   **{row.term + "_se": row.se for row in c.itertuples()}})
    path = pd.DataFrame(pr)
    for c in ("any_now", "placebo:ended", "placebo:later"):
        if c in path:
            path[c + "_cum"] = path[c].cumsum()
    return lines, tab, path



def kind_paths(r: pd.DataFrame, paths: np.ndarray, kinds=("direct_ownership_major", "shared_board")) -> pd.DataFrame:
    """Cumulative abnormal return from day -10 to each day d of the linked companies, by kind (signed responses, two-way
    FE, event-clustered s.e.): the figure of the report."""
    r, terms = fe_design(r.reset_index(drop=True))
    use = ["now:" + k for k in kinds if "now:" + k in r] + ["placebo:ended", "placebo:later"]
    cum = np.cumsum(paths, axis=1)
    rows = []
    for d in range(paths.shape[1]):
        r["y"] = cum[:, d]
        t = fe_regression(r, ["y"], [c for c in terms])
        t = t[t.term.isin(use)]
        rows.append({"day": WIN[0] + d, **{f"{x.term.split(':')[1]}": x.coef for x in t.itertuples()},
                     **{f"{x.term.split(':')[1]}_se": x.se for x in t.itertuples()}})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()
