"""Share-count adjustment factors (bonus shares, splits, rights issues) from the daily prices, no LLM.

    python -m ownership.collector.scrapers.corporate_actions --out test4        -> <out>/bvmt/adjustment_factors.csv

On an ex-date the reference price falls below the previous close by more than the dividend:
    factor = (previous close - dividend) / reference         (bonus 1 new for 5 old -> 1.2, 2-for-1 split -> 2)
Dividends: calendar_dividends.csv (2008->) + dividends_history.csv (old site's yearly tables 2008-2016, for the
security-years the calendar lacks).
Kept when factor >= 1.03 and the new level holds (median close of the next 5 sessions within 25 % of the reference, not
back near the previous close = not a misprint). kind:
  bonus_split   CONFIRMED: a bulletin notice of that security with ratio a/b (1 + a/b = factor within 2 %, notice
                -120..+30 days), or a bonus rights line ("DA a/b") detached that day, or a factor >= 1.15 = 1 + 1/b
                (b <= 10) too large for a dividend -> used = 1 (share counts x factor). `evidence` says which.
  dividend_or_unknown  factor < 1.15 without confirmation: mostly dividends missing from the calendar -> used = 0
  rights_other  larger, unconfirmed (cash rights issue, theoretical price) -> used = 0
Also splits whose reference price was NOT adjusted on the ex-date (2006-2007): reference = previous close, closes hold at
previous close / k (k = 2..10) -> factor k, `unadjusted_ref` = 1, bonus_split (found by comparing with ilboursa's steps).
cum_factor(sid, date) = product of used factors with ex_date > date -> past share counts in today's units.
"""
from __future__ import annotations

import argparse
import re
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd


def simple_ratio(f: float, tol: float = 0.015) -> str:
    best = None
    for b in range(1, 21):
        for a in range(1, 21):
            r = 1 + a / b
            if abs(f / r - 1) <= tol and (best is None or abs(f / r - 1) < best[0]):
                best = (abs(f / r - 1), f"{Fraction(a, b).numerator}/{Fraction(a, b).denominator}")
    for k in range(2, 11):
        if abs(f / k - 1) <= tol and (best is None or abs(f / k - 1) < best[0]):
            best = (abs(f / k - 1), f"split {k}:1")
    return best[1] if best else ""


def build(out: Path) -> pd.DataFrame:
    b = out / "bvmt"
    p = pd.read_csv(b / "prices_history.csv", usecols=["date", "security_id", "ref_price", "close", "flag"],
                    dtype={"security_id": str, "flag": str}, low_memory=False)
    p = p[(p.flag.fillna("") != "suspect_source") & p.security_id.notna() & (p.security_id != "")]
    p = p.sort_values(["security_id", "date"]).drop_duplicates(["security_id", "date"], keep="last")
    div = pd.DataFrame(columns=["security_id", "date", "dividend"])
    if (b / "calendar_dividends.csv").exists():
        c = pd.read_csv(b / "calendar_dividends.csv", dtype=str)
        div = pd.DataFrame({"security_id": c["isin"], "date": c["date"].str[:10],
                            "dividend": pd.to_numeric(c["amount_tnd"].str.replace(",", "."), errors="coerce")})
    # yearly tables of the old exchange site 2008-2016 (same ex-date as the calendar on 98 % of the security-years in
    # both): add the security-years the calendar lacks (thin until 2013)
    if (b / "dividends_history.csv").exists():
        h = pd.read_csv(b / "dividends_history.csv", dtype={"security_id": str, "date": str}).dropna(subset=["security_id", "date"])
        h = pd.DataFrame({"security_id": h.security_id, "date": h.date.str[:10], "dividend": h.amount_tnd})
        have = set(zip(div.security_id, div.date.str[:4]))
        h = h[[(s_, d_[:4]) not in have for s_, d_ in zip(h.security_id, h.date)]]
        div = pd.concat([div, h], ignore_index=True)
    if len(div):
        div = div.groupby(["security_id", "date"], as_index=False).dividend.sum()
    rows = []
    for sid, g in p.groupby("security_id"):
        g = g.reset_index(drop=True)
        prev = g.close.shift(1)
        dd = div[div.security_id == sid]
        dv = np.zeros(len(g))
        if len(dd):
            gd = pd.to_datetime(g.date).to_numpy()
            for t, amt in zip(pd.to_datetime(dd.date), dd.dividend):
                k = np.searchsorted(gd, np.datetime64(t))        # first session on / after the ex-date
                if k < len(gd) and (gd[k] - np.datetime64(t)) <= np.timedelta64(4, "D"):
                    dv[k] += amt if amt == amt else 0
        ref, cl, pc = g.ref_price.to_numpy(float), g.close.to_numpy(float), prev.to_numpy(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            f = (pc - dv) / ref
        for i in np.where((f >= 1.03) & (ref > 0) & (pc > 0))[0]:
            nxt = cl[i:i + 5]
            nxt = nxt[~np.isnan(nxt)]
            if not len(nxt):
                continue
            med = float(np.median(nxt))
            holds = abs(med / ref[i] - 1) <= 0.25 and abs(med / pc[i] - 1) > abs(med / ref[i] - 1)
            if not holds:
                continue
            ratio = simple_ratio(float(f[i]))
            rows.append({"security_id": sid, "ex_date": g.date[i], "prev_date": g.date[i - 1], "prev_close": pc[i],
                         "ref_price": ref[i], "dividend": dv[i] or "", "dividend_known": int(sid in set(div.security_id)),
                         "factor": round(float(f[i]), 4), "ratio": ratio})
        # splits printed WITHOUT an adjusted reference (2006-2007: TL 2-for-1, SOTUMAG and ATL 10-for-1): reference =
        # previous close, but the closes from that day on hold at previous close / k (k = 2..10)
        with np.errstate(divide="ignore", invalid="ignore"):
            jump = pc / cl
            near_ref = np.abs(ref / pc - 1) <= 0.02
        for i in np.where((jump >= 1.8) & np.isfinite(jump) & near_ref & (pc > 0) & (cl > 0))[0]:
            nxt = cl[i:i + 5]
            nxt = nxt[~np.isnan(nxt) & (nxt > 0)]
            if len(nxt) < 3:
                continue
            k = round(float(jump[i]))
            if 2 <= k <= 10 and abs(jump[i] / k - 1) <= 0.06 and abs(float(np.median(nxt)) / (pc[i] / k) - 1) <= 0.25:
                rows.append({"security_id": sid, "ex_date": g.date[i], "prev_date": g.date[i - 1], "prev_close": pc[i],
                             "ref_price": ref[i], "dividend": "", "dividend_known": int(sid in set(div.security_id)),
                             "factor": float(k), "ratio": f"split {k}:1", "unadjusted_ref": 1})
    a = pd.DataFrame(rows)
    if not len(a):
        return a
    # confirmation of a bonus / split: a bulletin notice of the security with the same ratio (-120..+30 days), or a
    # rights line with that ratio on the date, or a factor too large for a dividend (>= 1.15 and 1/b with b <= 10)
    conf = {}
    n = pd.read_csv(b / "bulletin_notices.csv", dtype=str).fillna("") if (b / "bulletin_notices.csv").exists() else pd.DataFrame()
    if len(n):
        n = n[n.ratio != ""]
        for r in n.itertuples():
            m = re.match(r"^0*(\d+)\s*/\s*0*(\d+)$", r.ratio)
            if not m or int(m.group(2)) == 0:
                continue
            fac = 1 + int(m.group(1)) / int(m.group(2))
            for sid in set((r.linked_security_ids + " " + r.isins).split()):
                conf.setdefault(sid, []).append((r.first_date, fac, f"notice {r.first_date} {r.ratio}"))
    rl = b / "rights_lines.csv"
    rl_by_date = {}
    if rl.exists():
        r = pd.read_csv(rl, dtype=str).fillna("")
        r = r[(r.right_type == "DA") & (r.ratio_new != "") & (r.ratio_old != "") & (r.detach_date != "")]
        for x in r.itertuples():
            if int(x.ratio_old):
                rl_by_date.setdefault(x.detach_date, []).append((1 + int(x.ratio_new) / int(x.ratio_old), f"rights line {x.label}"))
    kind, used, ev = [], [], []
    for r in a.itertuples():
        e = ""
        for d0, fac, txt in conf.get(r.security_id, []):
            dd = (pd.Timestamp(r.ex_date) - pd.Timestamp(d0)).days
            if -30 <= dd <= 120 and abs(r.factor / fac - 1) <= 0.02:
                e = txt
                break
        if not e:
            for fac, txt in rl_by_date.get(r.ex_date, []):
                if abs(r.factor / fac - 1) <= 0.02:
                    e = txt
                    break
        if not e and r.factor >= 1.8:          # confirmed bonus + split the same day (STAR 2025-12-22: 7/6 bonus x 2-for-1)
            cands = [(fac, txt) for fac, txt in rl_by_date.get(r.ex_date, [])] + \
                    [(fac, txt) for d0, fac, txt in conf.get(r.security_id, [])
                     if -30 <= (pd.Timestamp(r.ex_date) - pd.Timestamp(d0)).days <= 120]
            for fac, txt in cands:
                k = round(r.factor / fac)
                if 2 <= k <= 10 and abs(r.factor / (fac * k) - 1) <= 0.02:
                    e = f"{txt} + split {k}:1"
                    break
        big = bool(r.ratio) and r.factor >= 1.15 and ((r.ratio.startswith("1/") and int(r.ratio.split("/")[1]) <= 10)
                                                     or r.ratio.startswith("split") or (r.ratio.endswith("/1") and r.factor >= 1.8))
        if not e and getattr(r, "unadjusted_ref", 0) == 1:
            e = "price only (reference not adjusted, closes hold at previous close / k)"
        if not e and big:
            e = "price only (factor too large for a dividend)"
        kind.append("bonus_split" if e else ("dividend_or_unknown" if r.factor < 1.15 else "rights_other"))
        used.append(int(bool(e)))
        ev.append(e)
    a["kind"], a["used"], a["evidence"] = kind, used, ev
    return a


def cum_factors(a: pd.DataFrame):
    """-> function(security_id, date) = product of used factors with ex_date > date."""
    used = a[a.used == 1] if len(a) else a
    by = {sid: (g.ex_date.to_numpy(), g.factor.to_numpy(float)) for sid, g in used.sort_values("ex_date").groupby("security_id")}

    def f(sid: str, date: str) -> float:
        x = by.get(sid)
        if x is None:
            return 1.0
        k = np.searchsorted(x[0], date, side="right")
        return float(np.prod(x[1][k:])) if k < len(x[1]) else 1.0
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="raw")
    a = ap.parse_args()
    out = Path(a.out)
    d = build(out)
    d.to_csv(out / "bvmt" / "adjustment_factors.csv", index=False)
    print(f"{len(d)} ex-dates with factor >= 1.03 -> {out / 'bvmt' / 'adjustment_factors.csv'}")
    print("  ", d.kind.value_counts().to_dict(), "| evidence:", d[d.used == 1].evidence.str.split().str[0].value_counts().to_dict())


if __name__ == "__main__":
    main()
