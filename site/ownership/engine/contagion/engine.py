"""Contagion engine: which listed companies a shock to one company reaches, how much and when.

    python -m ownership.engine.contagion.engine fit --out test4
        -> test4/contagion/passthrough.csv: per link kind, the share of the shocked company's own 6-day abnormal move
           (days 0-5) that a company linked to it AT THAT TIME shows over the same days, beyond its usual move and the
           event's (two-way fixed effects as in ownership.engine.contagion.study, event-clustered s.e.), + the day-0 share
    python -m ownership.engine.contagion.engine predict --out test4 --company SFBT --date 2026-11-13 --shock -0.10
        -> the listed companies linked to it on that date (dated graph), each with its link kinds, the expected move
           (pass-through x shock, 95 % range), how much of it on day 0, and its own next publication (disclosure calendar:
           the response comes before the company's own figures)
Only kinds whose pass-through is significant (|t| >= 2) get a forecast; the others are listed as linked, no expected move.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ownership.engine.contagion.links import Links
from ownership.engine.contagion.panel import Panel
from ownership.engine.contagion.study import fe_regression


def own_move(P: Panel, sid: str, row: int, days=(0, 5)) -> float:
    j = P.col.get(sid)
    if j is None:
        return np.nan
    r = P.abnormal(j, row, win=(days[0], days[1]))
    return float(np.nansum(r[0])) if r is not None else np.nan


# engine v2 (2026-11-15): the kinds whose pass-through depends on the link's strength / the shock's direction, both
# found in 2004-2020 AND 2021-2026 separately (contagion/features.py, report ch. 12):
#   direct_ownership_major -> direct_ownership_control (stake >= 50 % or subsidiary) / direct_ownership_20_50
#   shared_board           -> shared_board_down (drops: ~0 in every period) / shared_board_up
# + controls (estimated, never used for a forecast): same sector, chains of 2 / 3 carrying links (responder not linked now)
CONTROLS = ("ctrl_same_sector", "ctrl_chain_2", "ctrl_chain_3")


def add_features(out: Path, r: pd.DataFrame, P: Panel) -> pd.DataFrame:
    """Shocked company, same sector, stake and chain length of every response (ownership.engine.contagion.features output)."""
    p = out / "contagion" / "response_features.csv.gz"
    if not p.exists():
        raise SystemExit(f"{p} missing: run python -m ownership.engine.contagion.features --out {out} (after ownership.engine.contagion.study)")
    r = r.assign(dirn=r.shock_id.str.split(":").str[0], ev0=r.event % 10 ** 6)
    f = pd.read_csv(p).rename(columns={"event": "ev0"}).drop(columns=["date"])
    nodes = pd.read_csv(out / "graph" / "nodes.csv", dtype=str, keep_default_na=False, low_memory=False)
    sec = dict(zip(nodes.node_id, nodes.sector))
    a_of = {}
    for nm in ("down", "up"):
        sh = pd.read_csv(out / "contagion" / f"shocks_{nm}.csv")
        sh = sh[sh.security_id.isin(set(P.ids))].reset_index(drop=True)
        a_of.update({(nm, i): a for i, a in enumerate(sh.security_id)})
    r["a"] = [a_of[(d, e)] for d, e in zip(r.dirn, r.ev0)]
    r = r.merge(f.drop(columns=["a"]), on=["dirn", "ev0", "b"], how="left")
    for c in ("own_pct_ab", "own_pct_ba", "n_board", "n_holder", "hops", "n_paths"):
        r[c] = r[c].fillna(0)
    r["pct"] = np.maximum(r.own_pct_ab, r.own_pct_ba)
    r["same_sector"] = [bool(sec.get(a)) and sec.get(a) == sec.get(b) for a, b in zip(r.a, r.b)]
    return r


def load_responses(out: Path, P: Panel, spec: str = "v2") -> tuple[pd.DataFrame, list[str]]:
    """Responses of ownership.engine.contagion.study (drops and jumps) with x = the shocked company's own 6-day abnormal move and the
    regressors x:<kind> = x for the responses linked by that kind at the time (else 0). spec v1 = one term per kind
    (first engine; the by-cause / by-size splits use it); v2 = strength / direction splits + controls (above)."""
    res = out / "contagion"
    frames = []
    for name in ("price_down", "price_up"):
        r = pd.read_csv(res / f"responses_{name}.csv.gz", keep_default_na=False, na_values=[""])
        sh = pd.read_csv(res / f"shocks_{'down' if name == 'price_down' else 'up'}.csv")
        sh = sh[sh.security_id.isin(set(P.ids))].reset_index(drop=True)
        # event i of the responses = row i of the shock list (same filter as ownership.engine.contagion.study)
        moves = {i: own_move(P, s, int(t)) for i, (s, t) in enumerate(zip(sh.security_id, sh.row))}
        sid_of = {i: f"{name.replace('price_', '')}:{s}:{d}" for i, (s, d) in enumerate(zip(sh.security_id, sh.date))}
        r["x"] = r.event.map(moves)
        r["shock_id"] = r.event.map(sid_of)       # = ownership.engine.contagion.news shock ids (cause of the shock)
        r["event"] = r.event + (0 if name == "price_down" else 10 ** 6)
        frames.append(r)
    r = pd.concat(frames, ignore_index=True).dropna(subset=["x"])
    r["kinds"] = r.kinds.fillna("")
    r["y"] = r.car_d0 + r.car_d1_5
    r["y0"] = r.car_d0
    if spec == "v2":
        r = add_features(out, r, P)
    kinds = sorted({k for ks in r[r.group == "now"].kinds for k in ks.split("+") if k})
    terms = []
    for k in kinds:
        d = ((r.group == "now") & r.kinds.str.split("+").map(lambda s, k=k: k in s)).astype(float) * r.x
        if spec == "v2" and k == "direct_ownership_major":
            parts = {"direct_ownership_control": r.pct >= 50, "direct_ownership_20_50": r.pct < 50}
        elif spec == "v2" and k == "shared_board":
            parts = {"shared_board_down": r.dirn == "down", "shared_board_up": r.dirn == "up"}
        else:
            parts = {k: True}
        for name, m in parts.items():
            r["x:" + name] = d * m
            terms.append("x:" + name)
    for g, name in (("past", "x:placebo_ended"), ("future", "x:placebo_later")):
        r[name] = (r.group == g).astype(float) * r.x
        terms.append(name)
    if spec == "v2":
        r["x:ctrl_same_sector"] = r.x * r.same_sector
        for h in (2, 3):
            r[f"x:ctrl_chain_{h}"] = r.x * ((r.hops == h) & (r.group != "now"))
        terms += ["x:" + c for c in CONTROLS]
    return r, terms


def fit(out: Path, r: pd.DataFrame | None = None, terms: list[str] | None = None, save: bool = True) -> pd.DataFrame:
    res = out / "contagion"
    if r is None:
        r, terms = load_responses(out, Panel(out))
    kinds = [t[2:] for t in terms if not t.startswith("x:placebo")]
    t = fe_regression(r, ["y", "y0"], terms)
    w = t.pivot(index="term", columns="y", values=["coef", "se", "t"])
    w.columns = [f"{a}_{b}" for a, b in w.columns]
    w = w.reset_index()
    w["kind"] = w.term.str[2:]
    n = {k: int((r["x:" + k] != 0).sum()) for k in kinds}
    w["n"] = w.kind.map(n)
    w["usable"] = (w.t_y.abs() >= 2) & ~w.kind.str.startswith("placebo") & ~w.kind.str.startswith("ctrl_")
    w = w[["kind", "n", "coef_y", "se_y", "t_y", "coef_y0", "se_y0", "t_y0", "usable"]].rename(columns={
        "coef_y": "passthrough_d0_5", "se_y": "se", "t_y": "t", "coef_y0": "passthrough_d0", "se_y0": "se_d0", "t_y0": "t_d0"})
    if save:
        w.to_csv(res / "passthrough.csv", index=False)
    return w


def validate(out: Path, split: str = "2021-01-01", spec: str = "v2", P: Panel | None = None) -> list[str]:
    """Out of sample: pass-through fitted on the shocks before `split`, forecasts for the linked responses after it.
    calibration = coefficient of the forecast in a regression of the actual 6-day response (two-way FE): 1 = right size;
    explained = share of the squared (FE-demeaned) response of the forecast responses removed by the forecast."""
    P = P or Panel(out)
    r, terms = load_responses(out, P, spec)
    train, test = r[r.date < split].reset_index(drop=True), r[r.date >= split].reset_index(drop=True)
    w = fit(out, train, terms, save=False).set_index("kind")
    use = [k for k in w.index if w.loc[k, "usable"]]
    test["pred"] = 0.0
    for k in sorted(use, key=lambda k: abs(w.loc[k, "passthrough_d0_5"])):   # the strongest kind wins, as in predict
        test["pred"] = np.where(test["x:" + k] != 0, w.loc[k, "passthrough_d0_5"] * test["x:" + k], test["pred"])
    c = fe_regression(test, ["y"], ["pred"]).iloc[0]
    lk = test[test.pred != 0]
    # sign check on the bigger forecasts, net of the event's and the company's usual move
    from ownership.engine.contagion.study import demean2
    g1, g2 = pd.factorize(test.event)[0], pd.factorize(test.b)[0]
    dm = demean2(test[["y", "pred"]].to_numpy(dtype=float), g1, g2)
    yd, pdm = dm[:, 0], dm[:, 1]
    m = (test.pred.abs() >= test.pred.abs()[test.pred != 0].median()).to_numpy() & (test.pred != 0).to_numpy()
    hit = float((np.sign(yd[m]) == np.sign(test.pred.to_numpy()[m])).mean()) if m.any() else np.nan
    f = (test.pred != 0).to_numpy()
    explained = 1 - float(((yd[f] - pdm[f]) ** 2).sum() / (yd[f] ** 2).sum()) if f.any() else np.nan
    lines = [f"[{spec}] out of sample: fitted on {train.event.nunique()} shocks before {split}, tested on {test.event.nunique()} after",
             "  kinds used: " + ", ".join(f"{k} {w.loc[k, 'passthrough_d0_5']:.3f} (t {w.loc[k, 't']:.1f})" for k in use),
             f"  {len(lk)} linked responses with a forecast; calibration {c.coef:.2f} (s.e. {c.se:.2f}, t {c.t:.1f}; 1 = right size, 0 = no information)",
             f"  same sign as the forecast (net of event and company effects), larger half of the forecasts: {hit:.0%} of {int(m.sum())}",
             f"  share of the forecast responses' squared move explained: {explained:+.2%}"]
    return lines


# causes named by the LLM (contagion/news.py) -> groups large enough to estimate a pass-through
CAUSE_GROUP = {"results": "results", "dividend": "payout_capital", "capital_operation": "payout_capital",
               "ownership_change": "ownership_deal", "deal": "ownership_deal", "governance": "other_news",
               "distress": "other_news", "legal_regulatory": "other_news", "rating": "other_news",
               "trading": "no_news", "none": "no_news"}
SPLIT_KINDS = ("direct_ownership_major", "shared_board")


def shock_groups(out: Path, by: str = "cause") -> dict:
    """shock id -> group. by cause: the LLM's checked cause (contagion/shock_causes.csv; unverified answers and
    shocks not read -> left out); by documents: a text document about the company in the window or not
    (contagion/news/shock_items.jsonl.gz, no LLM); by news: a checked cause whose news direction matches the
    move (news_same_way), a cause with another or unclear direction (news_other_way), no news."""
    import gzip
    import json
    if by == "documents":
        p = out / "contagion" / "news" / "shock_items.jsonl.gz"
        return {r["id"]: ("documents" if r["n_text_docs"] else "no_documents")
                for r in map(json.loads, gzip.open(p, "rt", encoding="utf-8"))}
    c = pd.read_csv(out / "contagion" / "shock_causes.csv", dtype=str, keep_default_na=False)
    c = c[(c.verified == "1") & (c.cause != "")]
    if by == "news":                       # news that points the way the price moved / news pointing elsewhere / none
        news = c.cause.map(lambda k: CAUSE_GROUP.get(k, "other_news") != "no_news")
        return {i: ("no_news" if not n else "news_same_way" if s in ("1", "1.0") else "news_other_way")
                for i, n, s in zip(c.shock_id, news, c.consistent)}
    return {i: CAUSE_GROUP.get(k, "other_news") for i, k in zip(c.shock_id, c.cause)}


def fit_by_group(out: Path, by: str = "cause", r: pd.DataFrame | None = None, terms: list[str] | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Pass-through of the main link kinds split by the group of the shock (one regression: the other kinds and the
    placebos unsplit; shocks without a group are dropped)."""
    if r is None:
        r, terms = load_responses(out, Panel(out), spec="v1")
    if by in ("size", "direction"):        # from the responses themselves: |own 6-day move| terciles / drop or jump
        ev = r.drop_duplicates("shock_id").set_index("shock_id").x.abs()
        q1, q2 = ev.quantile([1 / 3, 2 / 3])
        g = ({i: "1_small" if a < q1 else "2_medium" if a < q2 else "3_large" for i, a in ev.items()} if by == "size"
             else {i: i.split(":")[0] for i in ev.index})
    else:
        g = shock_groups(out, by)
    r = r.assign(grp=r.shock_id.map(g)).dropna(subset=["grp"]).reset_index(drop=True)
    levels = sorted(r.grp.unique())
    t2 = [t for t in terms if t[2:] not in SPLIT_KINDS]
    for k in SPLIT_KINDS:
        if "x:" + k not in r:
            continue
        for lv in levels:
            r[f"x:{k}|{lv}"] = r["x:" + k] * (r.grp == lv)
            t2.append(f"x:{k}|{lv}")
    w = fe_regression(r, ["y"], t2)
    w = w[w.term.str.contains("|", regex=False)].copy()
    w["kind"], w["group"] = zip(*(t[2:].split("|") for t in w.term))
    w["shocks"] = [int(r[(r.grp == gg) & (r[t] != 0)].event.nunique()) for gg, t in zip(w.group, w.term)]
    w["responses"] = [int((r[t] != 0).sum()) for t in w.term]
    w = w[["kind", "group", "shocks", "responses", "coef", "se", "t"]].rename(columns={"coef": "passthrough_d0_5"})
    ev = r.drop_duplicates("event").grp.value_counts()
    lines = [f"pass-through by {by} ({r.event.nunique()} shocks with a group: " + ", ".join(f"{k} {v}" for k, v in ev.items()) + ")"]
    for x in w.itertuples():
        lines.append(f"  {x.kind:24s} {x.group:16s} {x.passthrough_d0_5:+.3f} (s.e. {x.se:.3f}, t {x.t:4.1f}); "
                     f"{x.shocks} shocks, {x.responses} linked responses")
    return w, lines


def resolve(out: Path, name: str) -> str:
    nodes = pd.read_csv(out / "graph" / "nodes.csv", dtype=str, keep_default_na=False, low_memory=False)
    nodes = nodes[nodes.kind.isin(["listed", "delisted"])]
    u = name.strip().upper()
    for col in ("node_id", "ticker", "name"):
        m = nodes[nodes[col].str.upper() == u]
        if len(m):
            return m.node_id.iloc[0]
    m = nodes[nodes.name.str.upper().str.contains(u, regex=False)]
    if len(m) == 1:
        return m.node_id.iloc[0]
    raise ValueError(f"company not found or ambiguous: {name} ({', '.join(m.name.head(8))})")


def v2_kinds(kinds: set, strength: dict, shock: float) -> set:
    """Link kinds of a pair -> the kinds of engine v2 (stake of the holding, direction of the shock)."""
    out = set()
    for k in kinds:
        if k == "direct_ownership_major":
            pct = max(strength.get("own_pct_ab", 0), strength.get("own_pct_ba", 0))
            out.add("direct_ownership_control" if pct >= 50 else "direct_ownership_20_50")
        elif k == "shared_board":
            out.add("shared_board_down" if shock < 0 else "shared_board_up")
        else:
            out.add(k)
    return out


def expected_publication(d: pd.DataFrame, date: str) -> str:
    """Next publication expected after `date`: each kind (type + month of the period it covers) comes back every year
    about the same day; its last date pushed forward by whole years (not only the last 12 months: the exchange's listing
    misses a whole round sometimes, e.g. no fourth-quarter figures listed in January 2026)."""
    d = d[d.best_published != ""]
    d0, cyc = pd.Timestamp(date), []
    for _, g in d.groupby([d.doc_type, d.period_end.str[5:7]]):
        k = pd.Timestamp(g.best_published.max())
        if k < d0 - pd.DateOffset(years=3):              # no longer published
            continue
        while k <= d0:
            k += pd.DateOffset(years=1)
        cyc.append(k)
    return min(cyc).strftime("%Y-%m-%d") + " (expected)" if cyc else ""


def predict(out: Path, company: str, date: str, shock: float) -> pd.DataFrame:
    res = out / "contagion"
    pt = pd.read_csv(res / "passthrough.csv").set_index("kind")
    nodes = pd.read_csv(out / "graph" / "nodes.csv", dtype=str, keep_default_na=False, low_memory=False)
    name = dict(zip(nodes.node_id, nodes.name))
    listed = set(nodes[nodes.kind.isin(["listed", "delisted"])].node_id)
    a = resolve(out, company)
    L = Links(out, listed)
    linked = {b: v["now"] for b, v in L.of(a, date).items() if v["now"]}
    from ownership.engine.contagion.features import Detail, stakes
    st = Detail(L, stakes(out)).strength(a, date)
    dc = pd.read_csv(out / "bvmt" / "disclosure_calendar.csv", dtype=str, keep_default_na=False)
    dc = dc[dc.doc_type.isin(["quarterly_indicators", "annual_fs", "half_year_fs", "fs"])]
    # next own publication: the last known one of the same kind + its usual cycle (the calendar holds past publications)
    rows = []
    for b, kinds in linked.items():
        kinds = v2_kinds(kinds, st.get(b, {}), shock)
        use = [k for k in kinds if k in pt.index and pt.loc[k, "usable"]]
        best = max(use, key=lambda k: abs(pt.loc[k, "passthrough_d0_5"]), default="")
        r = {"company": name.get(b, b), "id": b, "link_kinds": "+".join(sorted(kinds)), "used_kind": best}
        if best:
            c, se = pt.loc[best, "passthrough_d0_5"], pt.loc[best, "se"]
            r.update(expected_move_d0_5=c * shock, low=(c - 1.96 * se) * shock, high=(c + 1.96 * se) * shock,
                     share_day0=pt.loc[best, "passthrough_d0"] / c if c else np.nan)
        pubs = sorted(d for d in dc[dc.security_id == b].best_published if d)
        past = [d for d in pubs if d <= date]
        nxt = [d for d in pubs if d > date]
        r["last_publication"] = past[-1] if past else ""
        r["next_publication"] = nxt[0] if nxt else ""
        if not nxt:                                   # not published yet: expected from the yearly cycle
            r["next_publication"] = expected_publication(dc[dc.security_id == b], date)
        rows.append(r)
    d = pd.DataFrame(rows)
    if len(d) and "expected_move_d0_5" in d:
        d = d.sort_values("expected_move_d0_5", key=lambda s: -s.abs().fillna(0))
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fit", "predict", "validate", "by-cause", "by-documents", "by-news", "by-size", "by-direction"])
    ap.add_argument("--out", default="test4")
    ap.add_argument("--company")
    ap.add_argument("--date", default=pd.Timestamp.today().strftime("%Y-%m-%d"))
    ap.add_argument("--shock", type=float, default=-0.10, help="the company's own abnormal move, e.g. -0.10 = -10 %%")
    a = ap.parse_args()
    out = Path(a.out)
    if a.cmd in ("by-cause", "by-documents", "by-news", "by-size", "by-direction"):
        by = a.cmd.split("-")[1]
        w, lines = fit_by_group(out, by)
        w.to_csv(out / "contagion" / f"passthrough_by_{by}.csv", index=False)
        (out / "contagion" / f"passthrough_by_{by}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n".join(lines))
        return
    if a.cmd == "validate":
        P = Panel(out)
        lines = validate(out, spec="v1", P=P) + validate(out, spec="v2", P=P)
        (out / "contagion" / "validation.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n".join(lines))
    elif a.cmd == "fit":
        w = fit(out)
        pd.set_option("display.width", 200)
        print(w.round(4).to_string(index=False))
    else:
        d = predict(out, a.company, a.date, a.shock)
        pd.set_option("display.width", 220)
        pd.set_option("display.max_colwidth", 40)
        print(f"shock {a.shock:+.1%} to {a.company} on {a.date}: {len(d)} listed companies linked at that date")
        print(d.round(4).to_string(index=False) if len(d) else "(none)")


if __name__ == "__main__":
    main()
