"""T2: Build canonical 75-equity master_stocks.csv via majority vote per row position.

Validates:
- Exact count == 75 equities (writes BLOCKERS.md and exits 1 if not 75)
- ISO 6166 check digit (soft validation flag `iso6166_ok`)
- Cross-check against Kaggle history (`data/kaggle/sotcks_list.csv` & `ALL_DATA.csv`)

Usage:
  python build_master.py --limit 2
  python build_master.py
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from config import KAGGLE_DIR, ROOT

STATUS_CSV = ROOT / "data" / "processed" / "v3" / "date_status.csv"
EXT_DIR = ROOT / "data" / "extracted"
OUT_CSV = ROOT / "data" / "processed" / "v3" / "master_stocks.csv"


def iso6166_valid(isin: str) -> bool:
    """Validate ISO 6166 ISIN check digit (letters A-Z -> 10..35, Luhn mod 10)."""
    s = (isin or "").strip().upper()
    if len(s) != 12 or not s[:2].isalpha() or not s[2:].isalnum():
        return False
    digits = "".join(str(ord(c) - 55) if c.isalpha() else c for c in s)
    total = 0
    for idx, ch in enumerate(reversed(digits)):
        d = int(ch)
        if idx % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _majority(vals: list) -> object:
    clean = [v for v in vals if v is not None and str(v).strip() not in ("", "None", "nan")]
    if not clean:
        return None
    return Counter(clean).most_common(1)[0][0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    ds = pd.read_csv(STATUS_CSV)
    full_dates = ds[ds["status"] == "full_session"]["date"].tolist()

    # Collect 75-row full_session tables that carry ISINs (clean row-aligned sessions)
    clean_sessions: list[tuple[str, list[dict]]] = []
    for d in full_dates:
        p = EXT_DIR / f"{d}.json"
        if not p.exists():
            continue
        obj = json.loads(p.read_text(encoding="utf-8"))
        stocks = [r for r in obj.get("p22", {}).get("rows", []) if r.get("row_type") == "stock"]
        if len(stocks) == 75 and sum(bool(r.get("isin")) for r in stocks) >= 70:
            clean_sessions.append((d, stocks))
            if args.limit > 0 and len(clean_sessions) >= args.limit:
                break

    if not clean_sessions:
        (ROOT / "BLOCKERS.md").write_text(
            "# Blockers\n\n- T2: No 75-stock sessions with ISINs found in data/extracted/.\n",
            encoding="utf-8",
        )
        raise SystemExit(1)

    # Kaggle lookup for company names and historical overlap
    k_list = pd.read_csv(KAGGLE_DIR / "sotcks_list.csv")
    k_list["ticker"] = k_list["ticker"].str.strip().str.upper()
    k_names = dict(zip(k_list["ticker"], k_list["name"].astype(str).str.strip()))
    k_hist_tickers = set(pd.read_csv(KAGGLE_DIR / "ALL_DATA.csv", usecols=["Ticker"])["Ticker"].str.strip().str.upper())
    k_all = set(k_list["ticker"]) | k_hist_tickers

    rows = []
    for pos in range(75):
        pos_items = [st[pos] for _d, st in clean_sessions]
        isin = str(_majority([r.get("isin") for r in pos_items]) or "").strip().upper()
        mnemo = str(_majority([r.get("mnemo") for r in pos_items]) or "").strip().upper()
        sector = str(_majority([r.get("sector") for r in pos_items]) or "").strip().upper()
        grp_val = _majority([r.get("group") for r in pos_items])
        grp = int(grp_val) if grp_val is not None else None
        mode = _majority([r.get("mode") for r in pos_items])
        name = k_names.get(mnemo, mnemo)
        rows.append(
            {
                "isin": isin,
                "mnemo": mnemo,
                "name": name,
                "sector": sector,
                "group": grp,
                "mode": mode,
                "row_order": pos,
                "iso6166_ok": iso6166_valid(isin),
                "in_kaggle": mnemo in k_all,
            }
        )

    master = pd.DataFrame(rows)
    if len(master) != 75 or master["isin"].nunique() != 75 or master["mnemo"].nunique() != 75:
        (ROOT / "BLOCKERS.md").write_text(
            f"# Blockers\n\n- T2: Expected 75 unique equities, got rows={len(master)}, "
            f"unique_isin={master['isin'].nunique()}, unique_mnemo={master['mnemo'].nunique()}.\n",
            encoding="utf-8",
        )
        raise SystemExit(1)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    master.to_csv(OUT_CSV, index=False)
    print(
        f"wrote {OUT_CSV}: rows={len(master)} | sessions_voted={len(clean_sessions)} | "
        f"iso6166_ok={int(master['iso6166_ok'].sum())}/75 | in_kaggle={int(master['in_kaggle'].sum())}/75"
    )


if __name__ == "__main__":
    main()
