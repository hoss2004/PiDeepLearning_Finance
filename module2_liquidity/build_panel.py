"""Build a gate-filtered v3 equity panel without imputing source values."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pandas as pd

from config import ROOT
from repair_rows import repair_result
from self_heal import check_result, gate_fails

V3_DIR = ROOT / "data" / "processed" / "v3"
STATUS_CSV = V3_DIR / "date_status.csv"
CANON_CSV = V3_DIR / "canonical_rows.csv"
MASTER_CSV = V3_DIR / "master_stocks.csv"
UNMATCHED_CSV = V3_DIR / "unmatched_rows.csv"
EXT_DIR = ROOT / "data" / "extracted"
PANEL_CSV = V3_DIR / "daily_panel.csv"
QUALITY_JSON = V3_DIR / "data_quality.json"

PANEL_COLUMNS = [
    "date", "isin", "ticker", "sector", "group", "mode", "trades", "qty",
    "value_tnd", "close", "change_pct", "vwap", "row_verified",
]


def select_gate_passing_rows(
    canonical: pd.DataFrame,
    passing_dates: set[str],
    verified_rows: dict[tuple[str, str], bool],
) -> pd.DataFrame:
    """Keep only closed-set canonical rows from gate-passing dates."""
    panel = canonical[canonical["date"].astype(str).isin(passing_dates)].copy().reset_index(drop=True)
    panel["date"] = panel["date"].astype(str)
    panel["ticker"] = panel["ticker"].astype(str).str.strip().str.upper()
    panel["row_verified"] = [
        bool(verified_rows.get((d, t), False))
        for d, t in zip(panel["date"], panel["ticker"])
    ]
    return panel.reindex(columns=PANEL_COLUMNS)


def _gate_codes(failures: list[dict]) -> list[str]:
    return sorted({str(f.get("tag", "unknown")).split()[0] for f in failures})


def build_panel() -> tuple[pd.DataFrame, dict]:
    statuses = pd.read_csv(STATUS_CSV, dtype={"date": str})
    full_dates = statuses.loc[statuses["status"] == "full_session", "date"].astype(str).tolist()
    canonical = pd.read_csv(CANON_CSV, dtype={"date": str, "ticker": str, "isin": str})
    master_tickers = set(pd.read_csv(MASTER_CSV)["mnemo"].astype(str).str.upper())
    if not set(canonical["ticker"].dropna().str.upper()).issubset(master_tickers):
        raise ValueError("canonical_rows.csv contains a ticker outside master_stocks.csv")

    ticker_map_path = ROOT / "ticker_map.json"
    ticker_map = json.loads(ticker_map_path.read_text(encoding="utf-8")) if ticker_map_path.exists() else {}
    verified_rows: dict[tuple[str, str], bool] = {}
    before_pass: set[str] = set()
    after_pass: set[str] = set()
    before_failures: dict[str, list[str]] = {}
    after_failures: dict[str, list[str]] = {}

    for date in full_dates:
        path = EXT_DIR / f"{date}.json"
        if not path.exists():
            before_failures[date] = ["missing_extraction_json"]
            after_failures[date] = ["missing_extraction_json"]
            continue
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw_fails = gate_fails(check_result(raw))
        if not raw_fails:
            before_pass.add(date)
        else:
            before_failures[date] = _gate_codes(raw_fails)

        repaired = repair_result(copy.deepcopy(raw), ext_dir=EXT_DIR)
        repaired_fails = gate_fails(check_result(repaired))
        if not repaired_fails:
            after_pass.add(date)
        else:
            after_failures[date] = _gate_codes(repaired_fails)

        for row in repaired.get("p22", {}).get("rows", []):
            if row.get("row_type") != "stock":
                continue
            raw_ticker = str(row.get("mnemo") or "").strip().upper()
            ticker = str(ticker_map.get(raw_ticker, raw_ticker)).strip().upper()
            if ticker in master_tickers:
                verified_rows[(date, ticker)] = bool(row.get("row_verified", False))

    panel = select_gate_passing_rows(canonical, after_pass, verified_rows)
    if panel.duplicated(["date", "ticker"]).any():
        raise ValueError("canonical panel has duplicate (date, ticker) rows")

    counts = canonical[canonical["date"].isin(full_dates)].groupby("date")["ticker"].nunique()
    completeness = [
        {
            "date": date,
            "rows": int(counts.get(date, 0)),
            "expected": len(master_tickers),
            "fraction": round(float(counts.get(date, 0)) / max(len(master_tickers), 1), 4),
        }
        for date in full_dates
    ]
    if UNMATCHED_CSV.exists():
        unmatched = pd.read_csv(UNMATCHED_CSV, dtype={"date": str})
        unmatched = unmatched[unmatched["date"].astype(str).isin(full_dates)]
        unmatched_by_date = unmatched.groupby("date").size().to_dict()
    else:
        unmatched_by_date = {}

    denominator = len(full_dates)
    quality = {
        "n_full_sessions": denominator,
        "gate_pass_before_repair": {
            "dates": len(before_pass),
            "rate": round(len(before_pass) / denominator, 6) if denominator else None,
        },
        "gate_pass_after_repair": {
            "dates": len(after_pass),
            "rate": round(len(after_pass) / denominator, 6) if denominator else None,
        },
        "remaining_failing_dates": [
            {"date": date, "reason_codes": reasons}
            for date, reasons in sorted(after_failures.items())
        ],
        "completeness": {
            "expected_equities_per_date": len(master_tickers),
            "mean_rows_per_full_session": round(
                sum(r["rows"] for r in completeness) / denominator, 4
            ) if denominator else None,
            "by_date": completeness,
        },
        "unmatched_counts": {
            "total_full_session_rows": int(sum(unmatched_by_date.values())),
            "by_date": {str(k): int(v) for k, v in unmatched_by_date.items()},
        },
        "panel_rows": len(panel),
        "panel_gate_passing_dates": len(after_pass),
        "panel_row_verified": int(panel["row_verified"].sum()) if len(panel) else 0,
    }
    return panel, quality


def main() -> None:
    panel, quality = build_panel()
    V3_DIR.mkdir(parents=True, exist_ok=True)
    panel.to_csv(PANEL_CSV, index=False)
    QUALITY_JSON.write_text(json.dumps(quality, indent=2), encoding="utf-8")
    before = quality["gate_pass_before_repair"]["rate"]
    after = quality["gate_pass_after_repair"]["rate"]
    print(
        f"v3 panel: {len(panel)} rows; gate pass full_session before={before}, "
        f"after={after}; failing dates={len(quality['remaining_failing_dates'])}"
    )


if __name__ == "__main__":
    main()
