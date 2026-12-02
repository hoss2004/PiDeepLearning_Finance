"""Daily returns, volumes and the market index for the event studies.

Returns: close / reference - 1 (the exchange's reference price already removes dividends, bonus issues and splits; it is
the previous close otherwise); when the reference is missing (2004 partly), close / previous close - 1 except on an
ex-date of adjustment_factors.csv (left blank). Untraded days: close = reference -> return 0, volume 0 (kept, marked).
Market: TUNINDEX (index_history_devises.csv 2005-09 -> 2025-09, then the exchange's indices_recap 2025-2026); before
2005-09 the equal-weighted mean of the traded shares. Rows flagged suspect_source (misprinted bulletins) are blanked.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


class Panel:
    def __init__(self, out: Path):
        b = out / "bvmt"
        p = pd.read_csv(b / "prices_history_plus.csv", low_memory=False,
                        usecols=["date", "security_id", "market", "ref_price", "close", "volume", "turnover_tnd", "flag"])
        p = p[p.market.isin(["Cote", "Hors Cote", "?"]) & p.security_id.notna()]
        p = p.sort_values(["security_id", "date"]).drop_duplicates(["security_id", "date"], keep="last")
        prev = p.groupby("security_id").close.shift()
        ret = p.close / p.ref_price - 1
        alt = p.close / prev - 1
        ex = set()
        af = b / "adjustment_factors.csv"
        if af.exists():
            a = pd.read_csv(af, dtype=str)
            ex = set(zip(a.security_id, a.ex_date))
        no_ref = p.ref_price.isna() | (p.ref_price <= 0)
        alt = alt.where(~pd.Series([(s, d) in ex for s, d in zip(p.security_id, p.date)], index=p.index))
        p["ret"] = ret.where(~no_ref, alt)
        p.loc[p.flag.eq("suspect_source"), "ret"] = np.nan
        p.loc[p.ret.abs() > 0.5, "ret"] = np.nan          # splits / misprints the reference did not catch
        p["traded"] = (p.volume.fillna(0) > 0)
        self.dates = np.array(sorted(p.date.unique()))
        self.ids = np.array(sorted(p.security_id.unique()))
        self.R = p.pivot(index="date", columns="security_id", values="ret").reindex(index=self.dates, columns=self.ids).to_numpy()
        self.T = p.pivot(index="date", columns="security_id", values="traded").reindex(index=self.dates, columns=self.ids) \
            .fillna(False).to_numpy(dtype=bool)
        vol = p.pivot(index="date", columns="security_id", values="volume").reindex(index=self.dates, columns=self.ids)
        self.LV = np.log1p(vol.fillna(0).to_numpy())       # log(1 + shares traded)
        self.listed_on = ~np.isnan(self.R)                 # a price row that day
        self.col = {s: i for i, s in enumerate(self.ids)}
        self.row = {d: i for i, d in enumerate(self.dates)}
        self.M = self._market(out)

    def _market(self, out: Path) -> np.ndarray:
        b = out / "bvmt"
        idx = pd.Series(dtype=float)
        ti = b / "tunindex.csv"                    # web data folder: the series below, precomputed by the export
        if ti.exists():
            t = pd.read_csv(ti, dtype={"date": str})
            idx = t.set_index("date").value.astype(float)
        dv = b / "index_history_devises.csv"
        if dv.exists() and not ti.exists():
            d = pd.read_csv(dv)
            idx = d[d["index"] == "TUNINDEX"].set_index("date").value_tnd.astype(float)
        rec = sorted((b / "histdata" / "history" / "indices_recap__data").glob("*.csv"))
        if rec and not ti.exists():
            r = pd.concat([pd.read_csv(f, usecols=["date", "indexName", "currentIndex"]) for f in rec])
            r = r[r.indexName == "TUNINDEX"].drop_duplicates("date", keep="last").set_index("date").currentIndex.astype(float)
            idx = pd.concat([idx, r[~r.index.isin(idx.index)]]).sort_index()
        m = idx.reindex(self.dates)
        mret = (m / m.ffill().shift() - 1).where(m.notna()).to_numpy()
        # before the index (2004 - 2005-09) or on a missing day: equal-weighted mean of the traded shares
        ew = np.nanmean(np.where(self.T, self.R, np.nan), axis=1) if self.R.size else np.array([])
        return np.where(np.isnan(mret), ew, mret)

    def abnormal(self, j: int, t0: int, est=(-260, -21), win=(-10, 20)):
        """Market-model abnormal returns of share column j around row t0: alpha, beta fitted on the TRADED days of the
        estimation window (needs 60). Returns (ar over win as array, sigma, n_est) or None."""
        a, b = t0 + est[0], t0 + est[1]
        if a < 0 or t0 + win[1] >= len(self.dates):
            return None
        r, m, tr = self.R[a:b + 1, j], self.M[a:b + 1], self.T[a:b + 1, j]
        ok = tr & ~np.isnan(r) & ~np.isnan(m)
        if ok.sum() < 60:
            return None
        x, y = m[ok], r[ok]
        vx = x.var()
        beta = ((x - x.mean()) * (y - y.mean())).mean() / vx if vx > 0 else 0.0
        alpha = y.mean() - beta * x.mean()
        resid = y - alpha - beta * x
        sigma = resid.std(ddof=2)
        rw, mw = self.R[t0 + win[0]:t0 + win[1] + 1, j], self.M[t0 + win[0]:t0 + win[1] + 1]
        ar = rw - alpha - beta * mw
        return ar, sigma, int(ok.sum())

    def abnormal_volume(self, j: int, t0: int, est=(-260, -21), win=(-10, 20)):
        """log(1 + volume) minus its mean over the estimation window, in standard deviations."""
        a, b = t0 + est[0], t0 + est[1]
        if a < 0 or t0 + win[1] >= len(self.dates):
            return None
        e = self.LV[a:b + 1, j]
        s = e.std()
        if s <= 0:
            return None
        return (self.LV[t0 + win[0]:t0 + win[1] + 1, j] - e.mean()) / s
