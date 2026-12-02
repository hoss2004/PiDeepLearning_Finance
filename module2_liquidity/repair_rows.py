"""T4: Deterministic cross-day & cross-column numeric repair (no LLM calls).

Rules per stock and session (tolerances imported from config_gates.py):
  R1: qty * VWAP ~ value_tnd
  R2: VWAP_veille(D) == VWAP(D-1) when both exist and > 0
  R3: var_du_jour ~ (close(D)/close(D-1) - 1) * 100 (SOFT: corporate actions flag only)
  R4: YTD delta: YTD(D) - YTD(D-1) == day_qty/value (SOFT unless empirically verified)
  R5: sector and group subtotals + TOTAL vs p7(11+12+99)

Generates edit-distance-1 confusion-pair candidates (6<->8, 9<->0, 1<->7, 3<->8, 5<->6)
and dropped-1-digit candidates; keeps a candidate only if it is UNIQUE and maximizes
satisfied rules. Otherwise flags the row as unverified.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from config import ROOT
from config_gates import (
    R1_VWAP_REL_TOL,
    R2_VWAP_VEILLE_REL_TOL,
    R3_VAR_ABS_TOL,
    R4_YTD_ABS_TOL,
    RECON_ABS_TOL,
)

DIGIT_CONFUSIONS: dict[str, tuple[str, ...]] = {
    "6": ("8", "5"),
    "8": ("6", "3"),
    "9": ("0",),
    "0": ("9",),
    "1": ("7",),
    "7": ("1",),
    "3": ("8",),
    "5": ("6",),
}


def _n0(x: Any) -> float:
    if x in (None, ""):
        return 0.0
    if isinstance(x, (int, float)):
        return float(x)
    s = str(x).strip().replace("\u202f", "").replace("\xa0", "").replace(" ", "").replace("%", "").replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return 0.0


def _to_float(x: Any) -> float | None:
    if x in (None, ""):
        return None
    if isinstance(x, (int, float)):
        return float(x)
    s = str(x).strip().replace("\u202f", "").replace("\xa0", "").replace(" ", "").replace("%", "").replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return None


def check_r1(qty: Any, vwap: Any, close: Any, val: Any) -> bool:
    """R1: qty * VWAP (or close if VWAP missing) ~ value_tnd."""
    q = _n0(qty)
    v = _n0(val)
    if q == 0 and v == 0:
        return True
    vw = _to_float(vwap)
    cl = _to_float(close)
    px = vw if (vw is not None and vw > 0) else cl
    if not px or px <= 0 or q <= 0 or v <= 0:
        return False
    return abs(q * px - v) / max(v, 1.0) <= R1_VWAP_REL_TOL


def check_r2(vwap_veille: Any, prev_vwap: Any) -> bool | None:
    """R2: VWAP_veille(D) == VWAP(D-1) when both exist and are non-zero."""
    vv = _to_float(vwap_veille)
    pv = _to_float(prev_vwap)
    if not vv or not pv or vv <= 0 or pv <= 0:
        return None
    return abs(vv - pv) / max(pv, 1e-6) <= R2_VWAP_VEILLE_REL_TOL


def check_r3_soft(close_d: Any, var_d: Any, prev_close: Any) -> bool | None:
    """R3 (SOFT): var_du_jour ~ close(D)/close(D-1) - 1 (corporate actions can shift ref price)."""
    cd = _to_float(close_d)
    vd = _to_float(var_d)
    pc = _to_float(prev_close)
    if not cd or not pc or pc <= 0 or vd is None:
        return None
    expected_var = (cd / pc - 1.0) * 100.0
    return abs(vd - expected_var) <= R3_VAR_ABS_TOL


def check_r4_ytd(row: dict, prev_row: dict | None) -> bool | None:
    """R4 (SOFT): YTD qty/value(D) - YTD(D-1) == day qty/value when YTD fields exist."""
    if not prev_row:
        return None
    yq_d, yq_p = row.get("ytd_qty"), prev_row.get("ytd_qty")
    yv_d, yv_p = row.get("ytd_value"), prev_row.get("ytd_value")
    if yq_d is None or yq_p is None or yv_d is None or yv_p is None:
        return None
    ok_q = abs((yq_d - yq_p) - _n0(row.get("qty"))) <= R4_YTD_ABS_TOL
    ok_v = abs((yv_d - yv_p) - _n0(row.get("value_tnd"))) <= R4_YTD_ABS_TOL
    return ok_q and ok_v


def _int_candidates(val: int | None, allow_dropped_single: bool = True) -> list[int]:
    """Generate edit-distance-1 confusion-pair candidates and dropped-1-digit integers."""
    cands: set[int] = set()
    if val is None or val == 0:
        if allow_dropped_single:
            for d in range(1, 10):
                cands.add(d)
        return sorted(cands)
    s = str(int(val))
    for i, ch in enumerate(s):
        for rep in DIGIT_CONFUSIONS.get(ch, ()):
            cand_s = s[:i] + rep + s[i + 1 :]
            if not (len(cand_s) > 1 and cand_s.startswith("0")):
                cands.add(int(cand_s))
    # Dropped 1-digit prefix/suffix
    if len(s) <= 5:
        for d in "1234567890":
            if d != "0":
                cands.add(int(d + s))
            cands.add(int(s + d))
    cands.discard(int(val))
    return sorted(cands)


def _float_candidates(val: Any, decimals: int = 3) -> list[float]:
    fv = _to_float(val)
    if fv is None:
        return []
    s = f"{fv:.{decimals}f}"
    cands: set[float] = set()
    for i, ch in enumerate(s):
        for rep in DIGIT_CONFUSIONS.get(ch, ()):
            cand_s = s[:i] + rep + s[i + 1 :]
            try:
                cands.add(round(float(cand_s), decimals))
            except ValueError:
                pass
    cands.discard(round(float(val), decimals))
    return sorted(cands)


def _load_prev_session(date: str, ext_dir: Path) -> dict[str, dict]:
    files = sorted(p.stem for p in ext_dir.glob("*.json") if p.stem < date)
    for prev_d in reversed(files):
        try:
            obj = json.loads((ext_dir / f"{prev_d}.json").read_text(encoding="utf-8"))
            if obj.get("report_type", "standard") != "standard":
                continue
            stocks = [r for r in obj.get("p22", {}).get("rows", []) if r.get("row_type") == "stock"]
            if stocks:
                out = {}
                for r in stocks:
                    k = (r.get("isin") or r.get("mnemo") or "").strip().upper()
                    if k:
                        out[k] = r
                return out
        except Exception:
            continue
    return {}


def repair_result(res: dict, ext_dir: Path | None = None) -> dict:
    """Apply deterministic R1-R5 cross-day & subtotal numeric repair to extracted JSON."""
    if res.get("report_type", "standard") != "standard":
        return res
    rows = res.get("p22", {}).get("rows", [])
    if not rows:
        return res

    ext_dir = ext_dir or (ROOT / "data" / "extracted")
    prev_map = _load_prev_session(res.get("date", "9999-99-99"), ext_dir)
    stocks = [r for r in rows if r.get("row_type") == "stock"]
    subs = {re.sub(r"\s+", "", (r.get("sector") or "").upper()): r for r in rows if r.get("row_type") == "sector_subtotal"}
    g_map = {g.get("group"): g for g in res.get("p7", {}).get("groups", [])}

    # Normalize dash/None -> 0 on non-traded rows when close price is present
    for r in stocks:
        if r.get("close") is not None:
            if r.get("trades") is None and r.get("qty") is None and r.get("value_tnd") is None:
                r["trades"] = 0
                r["qty"] = 0
                r["value_tnd"] = 0.0
                if r.get("change_pct") is None:
                    r["change_pct"] = 0.0

    # Helper to compute sector/group subtotal residuals
    def sec_diff(sec_key: str, col: str) -> float | None:
        sub = subs.get(sec_key)
        if not sub or sub.get(col) is None:
            return None
        mem = [r for r in stocks if re.sub(r"\s+", "", (r.get("sector") or "").upper()) == sec_key]
        return float(sub[col]) - sum(_n0(r.get(col)) for r in mem)

    def grp_diff(grp: int | None, col: str) -> float | None:
        if grp not in g_map or g_map[grp].get(col) is None:
            return None
        mem = [r for r in stocks if r.get("group") == grp]
        return float(g_map[grp][col]) - sum(_n0(r.get(col)) for r in mem)

    # Pass A: Repair qty / value_tnd via R1 + R5 (only when sector or group R5 actually fails!)
    for r in stocks:
        sec_key = re.sub(r"\s+", "", (r.get("sector") or "").upper())
        grp = r.get("group")
        if check_r1(r.get("qty"), r.get("vwap"), r.get("close"), r.get("value_tnd")):
            continue
        dq, dv = sec_diff(sec_key, "qty"), sec_diff(sec_key, "value_tnd")
        dgq, dgv = grp_diff(grp, "qty"), grp_diff(grp, "value_tnd")
        r5_ok = (
            (dq is None or abs(dq) <= RECON_ABS_TOL)
            and (dv is None or abs(dv) <= RECON_ABS_TOL)
            and (dgq is None or abs(dgq) <= RECON_ABS_TOL)
            and (dgv is None or abs(dgv) <= RECON_ABS_TOL)
        )
        if r5_ok:
            continue

        # Try repairing qty when value_tnd is fixed, or value_tnd when qty is fixed
        best_cands: list[tuple[int, str, float]] = []
        for cq in _int_candidates(int(_n0(r.get("qty"))) if r.get("qty") is not None else None):
            if not check_r1(cq, r.get("vwap"), r.get("close"), r.get("value_tnd")):
                continue
            delta = cq - _n0(r.get("qty"))
            score = 1
            if dq is not None and abs(delta - dq) <= RECON_ABS_TOL:
                score += 2
            if dgq is not None and abs(delta - dgq) <= RECON_ABS_TOL:
                score += 2
            best_cands.append((score, "qty", cq))

        for cv in _int_candidates(int(round(_n0(r.get("value_tnd")))) if r.get("value_tnd") is not None else None):
            if not check_r1(r.get("qty"), r.get("vwap"), r.get("close"), cv):
                continue
            delta = cv - _n0(r.get("value_tnd"))
            score = 1
            if dv is not None and abs(delta - dv) <= RECON_ABS_TOL:
                score += 2
            if dgv is not None and abs(delta - dgv) <= RECON_ABS_TOL:
                score += 2
            best_cands.append((score, "value_tnd", float(cv)))

        if best_cands:
            best_cands.sort(key=lambda x: -x[0])
            top_score = best_cands[0][0]
            top = [c for c in best_cands if c[0] == top_score]
            if len(top) == 1 and top_score >= 3:
                _, field, val = top[0]
                r[field] = val

    # Pass B: Repair trades via R5 (dropped 1-digit or edit-distance-1 confusion) when sector/group trades fail
    for r in stocks:
        sec_key = re.sub(r"\s+", "", (r.get("sector") or "").upper())
        grp = r.get("group")
        dt = sec_diff(sec_key, "trades")
        dgt = grp_diff(grp, "trades")
        if dt is None or abs(dt) <= RECON_ABS_TOL:
            continue
        cur_t = int(_n0(r.get("trades"))) if r.get("trades") is not None else 0
        # Only repair trades on rows that actually traded (qty > 0) or have a unique match to sector/group delta
        if _n0(r.get("qty")) == 0 and _n0(r.get("value_tnd")) == 0:
            continue
        cands = []
        for ct in _int_candidates(cur_t if cur_t > 0 else None, allow_dropped_single=True):
            delta = ct - cur_t
            if abs(delta - dt) <= RECON_ABS_TOL and (dgt is None or abs(delta - dgt) <= RECON_ABS_TOL):
                score = 2 + (2 if dgt is not None else 0)
                cands.append((score, ct))
        if cands:
            cands.sort(reverse=True)
            top = [c for c in cands if c[0] == cands[0][0]]
            if len(top) == 1:
                r["trades"] = top[0][1]

    # Pass C: Repair close / change_pct using R3 (SOFT) + confusion pairs when close or var has OCR digit glitch
    for r in stocks:
        k = (r.get("isin") or r.get("mnemo") or "").strip().upper()
        prev = prev_map.get(k)
        if not prev:
            continue
        r3_ok = check_r3_soft(r.get("close"), r.get("change_pct"), prev.get("close"))
        if r3_ok is False:
            # Check if a unique 1-char confusion repair on close satisfies R3
            c_cands = [
                cc for cc in _float_candidates(r.get("close"), decimals=3)
                if check_r3_soft(cc, r.get("change_pct"), prev.get("close")) is True
            ]
            if len(c_cands) == 1:
                r["close"] = c_cands[0]
            else:
                r["r3_corp_action_flag"] = True

    # Pass D: Set row_verified (>= 2 independent rules pass)
    for r in stocks:
        k = (r.get("isin") or r.get("mnemo") or "").strip().upper()
        prev = prev_map.get(k)
        sec_key = re.sub(r"\s+", "", (r.get("sector") or "").upper())
        grp = r.get("group")

        rules_passed = 0
        if check_r1(r.get("qty"), r.get("vwap"), r.get("close"), r.get("value_tnd")):
            rules_passed += 1
        if check_r2(r.get("vwap_veille"), prev.get("vwap") if prev else None) is True:
            rules_passed += 1
        if check_r3_soft(r.get("close"), r.get("change_pct"), prev.get("close") if prev else None) is True:
            rules_passed += 1
        if check_r4_ytd(r, prev) is True:
            rules_passed += 1
        dt, dq, dv = sec_diff(sec_key, "trades"), sec_diff(sec_key, "qty"), sec_diff(sec_key, "value_tnd")
        if dt is not None and dq is not None and dv is not None and max(abs(dt), abs(dq), abs(dv)) <= RECON_ABS_TOL:
            rules_passed += 1
        gt, gq, gv = grp_diff(grp, "trades"), grp_diff(grp, "qty"), grp_diff(grp, "value_tnd")
        if gt is not None and gq is not None and gv is not None and max(abs(gt), abs(gq), abs(gv)) <= RECON_ABS_TOL:
            rules_passed += 1

        r["rules_passed"] = rules_passed
        r["row_verified"] = rules_passed >= 2
        r["unverified"] = not r["row_verified"]

    return res
