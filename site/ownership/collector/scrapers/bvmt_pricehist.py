"""One daily price history per share across both bulletin layouts.

    python -m ownership.collector.scrapers.bvmt_pricehist --out raw        (also run at the end of `bvmt prices`)

Inputs (written by `bvmt prices`): <out>/bvmt/prices.csv (ISIN layout, c1..c6) and prices_legacy.csv
(older layout: printed company name, no ISIN). Optional: histdata/derived/securities_latest.csv and
issuers.csv for more name forms.

Old names are linked to ISINs in this order (method column of legacy_names.csv):
  rename      (any step) a name that replaces another from one session to the next with ref = previous close
              inherits that name's ISIN
  continuity  on the last old-layout session (2021-08-27) and the first ISIN-layout one (2021-08-31) the old close
              (reference if untraded) equals a share's next reference; ties broken by name similarity
  continuity_near  same sessions, best name match whose price differs by at most 15 % (2021-08-30 is missing)
  name        printed prefix ("MONOPRIX - ...") or legal name equals a ticker / short name / legal name of
              any ISIN seen in the ISIN-layout bulletins or the securities master
  rename_chain  a rename chain whose names point to several ISINs: the best-evidenced ISIN wins for the whole chain
              (continuity > exact name > other name > rename); e.g. "BS - Banque du Sud" -> Attijari, not STB
  conflict_dropped  the same ISIN printed under names of two chains on the same days (> 5 overlapping sessions): the
              weaker link is dropped (LA CARTE (CI) was linked to ASTREE, a TUNIS RE "NS" line to TUNIS RE)
  (blank)     no match (mostly companies delisted before the layout change): security_id = "NAME:<key>" (glued
              numbers dropped: "Amen Lease 9,000 8,990 *" -> the Amen Lease id); preferred shares of such a company
              get their own id: "PBHT - ... (ADP)" -> "NAME:PBHT ADP"

Outputs:
  legacy_names.csv     name, name_prefix, isin, ticker, method, score, first/last date, days
  prices_history.csv   date, security_id, isin, ticker, name, market, group, mode, ref_price, open, high,
                       low, close, last, reservation, layout (isin | legacy), flag
                       close = OFFICIAL close (next session's reference): threshold price on H/B
                       reservation days, reference when untraded; last = last trade as printed
                       flag = suspect_source: one-day spike that reverts (misprint in the source PDF)
"""
from __future__ import annotations

import argparse
import re
import unicodedata
from pathlib import Path

STOP = {"SOCIETE", "STE", "DE", "DES", "DU", "D", "LA", "LE", "LES", "L", "ET", "SA", "S", "A", "EN", "AU", "AUX",
        "COMPAGNIE", "CIE", "GROUPE", "TUNISIENNE", "TUNISIEN", "TUNIS", "INTERNATIONALE", "SICAF", "ADP"}


def key(s) -> str:
    s = re.sub(r"[’'`´‘\-–—]", " ", str(s or ""))          # LAND’OR -> LAND OR (not LANDOR)
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().upper()
    return " ".join(re.sub(r"[^A-Z0-9]+", " ", s).split())


def tokens(s) -> set[str]:
    return {t for t in key(s).split() if t not in STOP and len(t) > 1}


def similarity(a, b) -> float:
    ta, tb = tokens(a), tokens(b)
    if not ta or not tb:
        return 0.0
    ca, cb = "".join(sorted(ta, key=key(a).find)), "".join(sorted(tb, key=key(b).find))
    if ca == cb:                                                       # AE TECH == AETECH
        return 1.0
    ka, kb = " ".join(t for t in key(a).split() if t not in STOP), " ".join(t for t in key(b).split() if t not in STOP)
    if len(ka.split()) >= 1 and len(kb.split()) >= 1 and (kb.startswith(ka + " ") or ka.startswith(kb + " ")) \
            and min(len(ka), len(kb)) >= 6:
        return 0.9                                                     # TUNISIE LEASING ~ TUNISIE LEASING F
    return len(ta & tb) / len(ta | tb)


def rename_links(leg):
    """Union-find over printed names: a name that disappears on one session and a new name whose next-session
    reference equals its close (reference if untraded) are the same security (renames, re-spellings)."""
    parent = {n: n for n in leg.name.unique()}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    leg = leg.assign(v=leg.close.fillna(leg.ref_price))
    by_date = {d: g for d, g in leg.groupby("date")}
    dates = sorted(by_date)
    links = 0
    import pandas as pd
    for d0, d1 in zip(dates, dates[1:]):
        if (pd.Timestamp(d1) - pd.Timestamp(d0)).days > 7:          # only consecutive sessions
            continue
        a, b = by_date[d0], by_date[d1]
        gone = a[~a.name.isin(set(b.name))]
        new = b[~b.name.isin(set(a.name))]
        for r in new.itertuples():
            cand = gone[(gone.v - r.ref_price).abs() < 1e-6]
            if len(cand) == 1 or (len(cand) > 1 and max(similarity(r.name, n) for n in cand.name) > 0):
                best = max(cand.name, key=lambda n: similarity(r.name, n)) if len(cand) > 1 else cand.name.iloc[0]
                parent[find(r.name)] = find(best)
                links += 1
    return {n: find(n) for n in parent}, links


def _isin_names(isin_rows, out: Path):
    """isin -> set of name forms (ticker, short name, legal name...)"""
    import pandas as pd
    names: dict[str, set[str]] = {}
    tick: dict[str, str] = {}
    for r in isin_rows[["isin", "ticker", "name"]].drop_duplicates().itertuples():
        names.setdefault(r.isin, set()).update({key(r.ticker), key(r.name)})
        tick[r.isin] = r.ticker
    der = out / "bvmt" / "histdata" / "derived"
    if (der / "securities_latest.csv").exists():
        s = pd.read_csv(der / "securities_latest.csv", dtype=str).fillna("")
        for r in s[s.nature.isin(["AA", "ADP"])].itertuples():
            names.setdefault(r.isincode, set()).update({key(r.mnemo), key(r.lib_valeur), key(r.emetteur)})
            tick.setdefault(r.isincode, r.mnemo)
    if (der / "issuers.csv").exists():
        i = pd.read_csv(der / "issuers.csv", dtype=str).fillna("")
        for r in i.itertuples():
            if r.issuer_code in names:          # issuer_code = ISIN of the main share line
                names[r.issuer_code].update({key(r.ticker), key(r.name_fr), key(r.legal_name)})
    return {k: {n for n in v if n} for k, v in names.items()}, tick


def match_names(leg, isin_rows, out: Path):
    import pandas as pd
    names, tick = _isin_names(isin_rows, out)
    leg_names = (leg.groupby("name").agg(name_prefix=("name_prefix", "first"), first=("date", "min"),
                                          last=("date", "max"), days=("date", "nunique")).reset_index())
    res = {n: {"isin": "", "method": "", "score": 0.0} for n in leg_names.name}

    # 1. continuity at the layout change (2021-08-27 -> 2021-08-31; the 2021-08-30 bulletin is not published,
    #    so prices can move in between: exact ref = previous close when unique, else best name match whose
    #    price is within +-15 %)
    last_leg = leg.date.max()
    nxt = isin_rows[isin_rows.date > last_leg]
    first_isin = nxt.date.min() if len(nxt) else None
    gap = (pd.Timestamp(first_isin) - pd.Timestamp(last_leg)).days if first_isin else 999
    boundary = {}
    if gap <= 7:                                            # consecutive (or nearly) sessions only
        a = leg[leg.date == last_leg].copy()
        a["v"] = a.close.fillna(a.ref_price)
        b = nxt[nxt.date == first_isin]
        for r in a.itertuples():
            sims = {row.isin: max([similarity(r.name, n) for n in names.get(row.isin, set())] +
                                  [similarity(r.name, row.name), similarity(r.name, row.ticker)])
                    for row in b.itertuples()}
            ratio = {row.isin: row.c1 / r.v - 1 for row in b.itertuples() if r.v}
            exact = [i for i, x in ratio.items() if abs(x) < 1e-6]
            if len(exact) == 1 or (exact and max(sims[i] for i in exact) > 0):
                best = max(exact, key=lambda i: sims[i])
                res[r.name] = {"isin": best, "method": "continuity", "score": round(sims[best], 3)}
            else:
                near = [i for i, x in ratio.items() if abs(x) <= 0.15 and sims[i] >= 0.3]
                if near:
                    best = max(near, key=lambda i: sims[i])
                    res[r.name] = {"isin": best, "method": "continuity_near", "score": round(sims[best], 3)}
                else:
                    continue
            boundary[r.name] = round(ratio[best], 4)

    # 2. names
    for r in leg_names.itertuples():
        if res[r.name]["isin"]:
            continue
        pre = key(r.name_prefix)
        legal = key(re.split(r"\s+[-–]\s+", r.name, maxsplit=1)[-1])
        best, score = "", 0.0
        for isin, forms in names.items():
            if pre and pre in forms or legal in forms:
                s = 1.0
            else:
                s = max(max(similarity(r.name, f), similarity(legal, f)) for f in forms)
            if s > score:
                best, score = isin, s
        if score >= 0.6:
            res[r.name] = {"isin": best, "method": "name", "score": round(score, 3)}
    groups, n_links = rename_links(leg)
    by_group: dict[str, set[str]] = {}
    for n, g in groups.items():
        if res[n]["isin"]:
            by_group.setdefault(g, set()).add(res[n]["isin"])
    for n, g in groups.items():
        isins = by_group.get(g, set())
        if not res[n]["isin"] and len(isins) == 1:
            res[n] = {"isin": next(iter(isins)), "method": "rename", "score": 0.0}
    print(f"  {n_links} name changes linked by price continuity between sessions")

    def strength(n):            # continuity at the layout switch > exact name > weaker name match > rename
        m, s = res[n]["method"], res[n]["score"]
        return (3 if m.startswith("continuity") else 2 if m == "name" and s >= 1.0 else 1 if m == "name" else 0, s)
    # names printed with price figures / markers glued on ("BS - Banque du Sud 7,390 7,410 *") join the chain of
    # the clean name
    names_set = set(leg_names.name)
    days = leg_names.set_index("name")["days"]
    short: dict[str, str] = {}                  # "EL WIFACK LEASING" -> its most printed full name "EL WIFACK LEASING - ..."
    for n in sorted(names_set, key=lambda x: -days[x]):
        short.setdefault(key(re.split(r"\s+[-–]\s+", n, maxsplit=1)[0]), n)
    for n in list(groups):
        c = re.sub(r"(?:\s+[\d.,]+)+\s*\**\s*$|\s+\*+\s*$", "", n).strip()
        if c != n:
            full = c if c in names_set else short.get(key(c))
            if full and full != n:
                groups[n] = groups[full]
    # (a) a rename chain (same security under successive names) with several ISINs: the best-evidenced ISIN wins
    #     ("BS - Banque du Sud" -> Attijari bank, not STB by a 0.9 name match; BTEI -> BTE, not BT)
    members: dict[str, list[str]] = {}
    for n, g in groups.items():
        members.setdefault(g, []).append(n)
    fixed = 0
    for g, ns in members.items():
        if len({res[n]["isin"] for n in ns if res[n]["isin"]}) > 1:
            best = max((n for n in ns if res[n]["isin"]), key=strength)
            for n in ns:
                if res[n]["isin"] and res[n]["isin"] != res[best]["isin"] and strength(n) < strength(best):
                    res[n] = {"isin": res[best]["isin"], "method": "rename_chain", "score": 0.0}
                    fixed += 1
    # (b) one ISIN printed under two names of different chains on the same sessions = two securities: the weaker
    #     match loses the ISIN (LA CARTE (CI) is not ASTREE; "TUNIS RE (Nouvelles Souscrites - NS)" is a new-share line)
    span = leg_names.set_index("name")[["first", "last"]]
    dropped = 0
    by_isin: dict[str, list[str]] = {}
    for n in res:
        if res[n]["isin"]:
            by_isin.setdefault(res[n]["isin"], []).append(n)
    for isin, ns in by_isin.items():
        for a in ns:
            for b in ns:
                if a < b and groups[a] != groups[b] and res[a]["isin"] == res[b]["isin"] == isin:
                    ov = (pd.Timestamp(min(span.at[a, "last"], span.at[b, "last"])) -
                          pd.Timestamp(max(span.at[a, "first"], span.at[b, "first"]))).days
                    if ov > 5:
                        lose = min((a, b), key=strength)
                        res[lose] = {"isin": "", "method": "conflict_dropped", "score": 0.0}
                        dropped += 1
    print(f"  ISIN conflicts: {fixed} names re-linked along their rename chain, {dropped} weaker links dropped")
    leg_names["group_name"] = leg_names.name.map(groups)
    out_df = leg_names.assign(isin=[res[n]["isin"] for n in leg_names.name],
                              method=[res[n]["method"] for n in leg_names.name],
                              score=[res[n]["score"] for n in leg_names.name])
    out_df["ticker"] = out_df["isin"].map(tick).fillna("")
    out_df["switch_price_change"] = out_df.name.map(boundary)     # ISIN-layout ref / old close - 1 at the switch
    dup = out_df[out_df["isin"].ne("")].groupby("isin").name.nunique()
    out_df["isin_shared_by_names"] = out_df["isin"].map(dup).fillna(0).astype(int)
    return out_df


def official_close(leg):
    """Old layout prints the last trade under 'Clôture'; the official close (= next reference) is the reserved
    threshold on H/B days and the reference when nothing traded - as c6 in the ISIN layout."""
    import numpy as np
    thr = leg.reservation.fillna("").isin(["H", "B"]) & leg.reservation_price.notna()
    return np.where(thr, leg.reservation_price, leg.close.fillna(leg.ref_price))


def spikes(h, jump: float = 0.15, back: float = 0.03):
    """'suspect_source' where the reference jumps > 15 % from the previous close (daily limits are about +-6 %)
    and the next reference is back within 3 % of that previous close (2017-07-05, 2020-03-26: rows printed
    against the wrong names)."""
    import numpy as np
    g = h.groupby("security_id")
    prev, nxt = g.close.shift(), g.ref_price.shift(-1)
    sp = ((h.ref_price / prev - 1).abs() > jump) & ((nxt / prev - 1).abs() < back)
    return np.where(sp.fillna(False), "suspect_source", "")


def build(out: Path) -> dict:
    import pandas as pd
    b = out / "bvmt"
    isin_rows = pd.read_csv(b / "prices.csv", dtype={"isin": str, "date": str}) if (b / "prices.csv").exists() \
        else pd.DataFrame(columns=["date", "isin", "ticker", "name", "market", "group", "mode", "c1", "c2", "c3",
                                   "c4", "c5", "c6", "reservation"])
    leg_path = b / "prices_legacy.csv"
    leg = pd.read_csv(leg_path, dtype={"date": str}) if leg_path.exists() and leg_path.stat().st_size > 200 \
        else pd.DataFrame()
    parts = []
    if len(isin_rows):
        parts.append(pd.DataFrame({
            "date": isin_rows.date, "security_id": isin_rows["isin"], "isin": isin_rows["isin"], "ticker": isin_rows.ticker,
            "name": isin_rows.name, "market": isin_rows.market, "group": isin_rows.group, "mode": isin_rows["mode"],
            "ref_price": isin_rows.c1, "open": isin_rows.c2, "high": isin_rows.c4, "low": isin_rows.c5,
            "close": isin_rows.c6, "last": isin_rows.c3, "reservation": isin_rows.reservation, "layout": "isin"}))
    done = {}
    if len(leg):
        m = match_names(leg, isin_rows, out)
        m.to_csv(b / "legacy_names.csv", index=False)
        done["legacy_names.csv"] = len(m)
        mp = m.set_index("name")
        isin = leg.name.map(mp["isin"]).fillna("")
        name_id = "NAME:" + leg.name.map(mp.group_name).map(
            lambda n: key(re.sub(r"(?:\s+[\d.,]+)+\s*\**\s*$", "", re.split(r"\s+[-–]\s+", n, maxsplit=1)[0])))
        # preferred shares of a delisted company are another security: "PBHT - Palm Beach Hôtels Tunisia (ADP)" printed
        # next to the ordinary line in 2007 -> NAME:PBHT ADP (before, the two lines collapsed into one row a day)
        name_id = name_id.where(~leg.name.str.contains(r"\(ADP\)|\bADP$", regex=True), name_id + " ADP")
        parts.append(pd.DataFrame({
            "date": leg.date, "security_id": isin.where(isin != "", name_id),
            "isin": isin, "ticker": leg.name.map(mp.ticker).fillna(""), "name": leg.name, "market": leg.market,
            "group": leg.group, "mode": leg["mode"], "ref_price": leg.ref_price, "open": leg.open, "high": leg.high,
            "low": leg.low, "close": official_close(leg), "last": leg.close, "reservation": leg.reservation,
            "layout": "legacy"}))
        print(f"  legacy names: {len(m)} -> ISIN by continuity {int(m.method.str.startswith('continuity').sum())}, "
              f"by name {int((m.method == 'name').sum())}, unmatched {int((m.method == '').sum())}")
    if parts:
        h = pd.concat(parts, ignore_index=True).sort_values(["security_id", "date"])
        h = h.drop_duplicates(["date", "security_id"], keep="last")
        h["flag"] = spikes(h)
        n_sp = int((h.flag != "").sum())
        if n_sp:
            print(f"  {n_sp} rows flagged suspect_source (one-day price spike that reverts, e.g. misprinted rows)")
        h.to_csv(b / "prices_history.csv", index=False)
        done["prices_history.csv"] = len(h)
        print(f"  prices_history.csv: {len(h):,} rows, {h.security_id.nunique()} securities, "
              f"{h.date.min()} .. {h.date.max()}")
    return done


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="raw")
    build(Path(ap.parse_args().out))


if __name__ == "__main__":
    main()
