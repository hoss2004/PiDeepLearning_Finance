"""T3: Closed-set canonicalization against data/processed/v3/master_stocks.csv.

Maps every raw stock row from full_session extracted JSONs strictly onto the
75-equity master table using:
  (1) exact ISIN
  (2) single-char ISIN confusion-pair repair landing in master (ranked by ISO 6166)
  (3) exact mnemo inside sector block (or unique exact mnemo in master)
  (4) row-order alignment inside sector block when counts match
  (5) unique same-sector fuzzy name/mnemo match

Never creates new tickers. Excludes group==32 and non-master secondary lines
(e.g. SFB02, PGH11, ...DA), logging every dropped row to unmatched_rows.csv.

Usage:
  python canonicalize.py --limit 10
  python canonicalize.py
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
from pathlib import Path

import pandas as pd

from build_master import iso6166_valid
from config import ROOT

MASTER_CSV = ROOT / "data" / "processed" / "v3" / "master_stocks.csv"
STATUS_CSV = ROOT / "data" / "processed" / "v3" / "date_status.csv"
EXT_DIR = ROOT / "data" / "extracted"
UNMATCHED_CSV = ROOT / "data" / "processed" / "v3" / "unmatched_rows.csv"
CANON_CSV = ROOT / "data" / "processed" / "v3" / "canonical_rows.csv"

CONFUSION_MAP: dict[str, list[str]] = {
    "6": ["8", "5"],
    "8": ["6", "3"],
    "9": ["0"],
    "0": ["9", "O"],
    "1": ["7", "I"],
    "7": ["1"],
    "3": ["8"],
    "5": ["6"],
    "O": ["0"],
    "I": ["1"],
}


def _norm_sec(s: str | None) -> str:
    return re.sub(r"[^A-Z]", "", (s or "").upper())


def _repair_isin_1char(raw_isin: str, master_isins: set[str]) -> str | None:
    s = (raw_isin or "").strip().upper().replace(" ", "")
    if len(s) != 12:
        return None
    cands: list[tuple[int, str]] = []
    for i, ch in enumerate(s):
        for rep in CONFUSION_MAP.get(ch, []):
            cand = s[:i] + rep + s[i + 1 :]
            if cand in master_isins:
                cands.append((1 if iso6166_valid(cand) else 0, cand))
    if not cands:
        return None
    cands.sort(reverse=True)
    if len(cands) > 1 and cands[0][0] == cands[1][0] and cands[0][1] != cands[1][1]:
        return None
    return cands[0][1]


def canonicalize_all(limit: int = 0) -> None:
    master = pd.read_csv(MASTER_CSV)
    master["sec_key"] = master["sector"].map(_norm_sec)
    isin_to_mnemo = dict(zip(master["isin"], master["mnemo"]))
    mnemo_set = set(master["mnemo"])
    master_isins = set(master["isin"])

    sec_mnemos: dict[str, list[str]] = {}
    sec_names: dict[str, list[tuple[str, str]]] = {}
    for r in master.itertuples(index=False):
        sec_mnemos.setdefault(r.sec_key, []).append(r.mnemo)
        sec_names.setdefault(r.sec_key, []).append((r.mnemo, re.sub(r"[^A-Z0-9]", "", str(r.name).upper())))

    ds = pd.read_csv(STATUS_CSV)
    dates = ds[ds["status"] == "full_session"]["date"].tolist()
    if limit > 0:
        dates = dates[:limit]

    raw_mnemos: set[str] = set()
    matched_rows: list[dict] = []
    unmatched_rows: list[dict] = []
    rule_counts: dict[str, int] = {}
    ticker_map: dict[str, str] = {}

    for d in dates:
        p = EXT_DIR / f"{d}.json"
        if not p.exists():
            continue
        obj = json.loads(p.read_text(encoding="utf-8"))
        stocks = [r for r in obj.get("p22", {}).get("rows", []) if r.get("row_type") == "stock"]

        # Precompute sector-block counts for step (4) row-order alignment
        sec_groups: dict[str, list[int]] = {}
        for idx, r in enumerate(stocks):
            sk = _norm_sec(r.get("sector"))
            sec_groups.setdefault(sk, []).append(idx)
        sec_pos_in_block: dict[int, int] = {}
        for sk, idxs in sec_groups.items():
            for pos_i, row_idx in enumerate(idxs):
                sec_pos_in_block[row_idx] = pos_i

        for idx, r in enumerate(stocks):
            raw_m = (r.get("mnemo") or "").strip().upper()
            raw_i = (r.get("isin") or "").strip().upper().replace(" ", "")
            raw_s = _norm_sec(r.get("sector"))
            grp = r.get("group")
            if raw_m:
                raw_mnemos.add(raw_m)

            # Exclude group 32 secondary lines immediately
            if grp == 32 or str(grp) == "32":
                unmatched_rows.append({"date": d, "raw_mnemo": raw_m, "raw_isin": raw_i, "sector": r.get("sector"), "group": grp, "reason": "group_32_secondary_line"})
                continue

            canon_m: str | None = None
            rule = ""

            # (1) Exact ISIN
            if raw_i in isin_to_mnemo:
                canon_m = isin_to_mnemo[raw_i]
                rule = "1_exact_isin"
            # (2) 1-char ISIN repair
            elif raw_i:
                rep_i = _repair_isin_1char(raw_i, master_isins)
                if rep_i and rep_i in isin_to_mnemo:
                    canon_m = isin_to_mnemo[rep_i]
                    rule = "2_isin_1char_repair"

            # (3) Exact mnemo inside sector block (or unique in master)
            if canon_m is None and raw_m in mnemo_set:
                if raw_s in sec_mnemos and raw_m in sec_mnemos[raw_s]:
                    canon_m = raw_m
                    rule = "3_exact_mnemo_sector"
                elif raw_m in mnemo_set:
                    canon_m = raw_m
                    rule = "3_exact_mnemo_master"

            # (4) Row-order alignment inside sector block when counts match
            if canon_m is None and raw_s in sec_mnemos and len(sec_groups.get(raw_s, [])) == len(sec_mnemos[raw_s]):
                canon_m = sec_mnemos[raw_s][sec_pos_in_block[idx]]
                rule = "4_sector_row_order"

            # (5) Unique fuzzy match inside same sector
            if canon_m is None and raw_s in sec_names and len(raw_m) >= 3:
                scored = []
                for m_cand, nm_cand in sec_names[raw_s]:
                    sc = max(
                        difflib.SequenceMatcher(None, raw_m, m_cand).ratio(),
                        difflib.SequenceMatcher(None, raw_m, nm_cand).ratio(),
                    )
                    if sc >= 0.78:
                        scored.append((sc, m_cand))
                scored.sort(reverse=True)
                if len(scored) == 1 or (len(scored) > 1 and scored[0][0] - scored[1][0] >= 0.08):
                    canon_m = scored[0][1]
                    rule = "5_fuzzy_same_sector"

            if canon_m is None:
                unmatched_rows.append({"date": d, "raw_mnemo": raw_m, "raw_isin": raw_i, "sector": r.get("sector"), "group": grp, "reason": "not_in_master"})
                continue

            assert canon_m in mnemo_set, f"Closed-set violation: {canon_m}"
            rule_counts[rule] = rule_counts.get(rule, 0) + 1
            if raw_m and raw_m != canon_m and re.match(r"^[A-Z0-9]{2,10}$", raw_m):
                ticker_map[raw_m] = canon_m

            m_row = master.loc[master["mnemo"] == canon_m].iloc[0]
            matched_rows.append(
                {
                    "date": d,
                    "isin": m_row["isin"],
                    "ticker": canon_m,
                    "sector": m_row["sector"],
                    "group": int(m_row["group"]),
                    "mode": m_row["mode"],
                    "trades": r.get("trades"),
                    "qty": r.get("qty"),
                    "value_tnd": r.get("value_tnd"),
                    "close": r.get("close"),
                    "change_pct": r.get("change_pct"),
                    "vwap": r.get("vwap"),
                    "canon_rule": rule,
                }
            )

    CANON_CSV.parent.mkdir(parents=True, exist_ok=True)
    cdf = pd.DataFrame(matched_rows)
    udf = pd.DataFrame(unmatched_rows)
    cdf.to_csv(CANON_CSV, index=False)
    udf.to_csv(UNMATCHED_CSV, index=False)
    (ROOT / "ticker_map.json").write_text(json.dumps(ticker_map, indent=2), encoding="utf-8")

    canon_tickers = set(cdf["ticker"].unique()) if len(cdf) else set()
    assert canon_tickers.issubset(mnemo_set), "Canonical tickers must be subset of master_stocks!"
    print(
        f"canonicalize v3: raw_mnemos={len(raw_mnemos)} -> canonical_equities={len(canon_tickers)} (<=75) | "
        f"matched_rows={len(cdf)} | dropped_rows={len(udf)}"
    )
    print("rules:", rule_counts)
    if len(udf):
        print("dropped reasons:", udf["reason"].value_counts().to_dict())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    canonicalize_all(limit=a.limit)
