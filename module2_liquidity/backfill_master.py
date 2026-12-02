"""Backfill v3: master map + MODE-DERIVED groups (Fixing->12, Continu->11).
BVMT rule: group 12 == fixing mode, group 11 == continu mode, group 99 rare/blocs.
Master map wins when known; mode derives otherwise; null mode stays null (-> VLM heal).
Free, no API calls. Run: python backfill_master.py
"""
import json
from pathlib import Path
from self_heal import check_result, gate_fails, OUT

VALID_GROUPS = {11, 12, 99}

def norm_int(v):
    if isinstance(v, bool): return None
    if isinstance(v, (int, float)): return int(v)
    if isinstance(v, str) and v.strip().lstrip("-").isdigit(): return int(v)
    return None

def group_from_mode(m):
    if not isinstance(m, str): return None
    s = m.strip().lower()
    if "fix" in s: return 12
    if "continu" in s: return 11
    return None

print("Building master map (valid group/sector readings only)...")
master = {}
for f in sorted(OUT.glob("*.json")):
    try:
        d = json.loads(f.read_text(encoding="utf-8"))
    except Exception:
        continue
    for r in d.get("p22", {}).get("rows", []):
        if r.get("row_type") != "stock" or not r.get("mnemo"):
            continue
        m = r["mnemo"].strip().upper()
        g = norm_int(r.get("group"))
        s = (r.get("sector") or "").strip() if isinstance(r.get("sector"), str) else None
        e = master.setdefault(m, {"group": None, "sector": None})
        if g in VALID_GROUPS: e["group"] = g
        if s and s.upper() not in ("", "NONE", "NULL"): e["sector"] = s

have_g = sum(1 for v in master.values() if v["group"])
have_s = sum(1 for v in master.values() if v["sector"])
print(f"master map: {len(master)} mnemos | group known: {have_g} | sector known: {have_s}")

print("\nApplying: master group -> else mode-derived group; master sector fill...")
patched = 0
stats = {"from_master": 0, "from_mode": 0, "still_null": 0}
for f in sorted(OUT.glob("*.json")):
    d = json.loads(f.read_text(encoding="utf-8"))
    changed = False
    for r in d.get("p22", {}).get("rows", []):
        if r.get("row_type") != "stock" or not r.get("mnemo"):
            continue
        m = r["mnemo"].strip().upper()
        mv = master.get(m, {"group": None, "sector": None})
        g = norm_int(r.get("group"))
        if g in VALID_GROUPS:
            stats["from_master"] += 1
        elif mv["group"]:
            r["group"] = mv["group"]; changed = True; stats["from_master"] += 1
        else:
            gm = group_from_mode(r.get("mode"))
            if gm:
                r["group"] = gm; changed = True; stats["from_mode"] += 1
            else:
                stats["still_null"] += 1
        cur = (r.get("sector") or "").strip() if isinstance(r.get("sector"), str) else ""
        if mv["sector"] and not cur:
            r["sector"] = mv["sector"]; changed = True
    if changed:
        f.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
        patched += 1
print(f"files patched: {patched}")
print(f"stock rows: valid-group kept {stats['from_master']} | newly assigned {stats['from_mode']} | unresolved {stats['still_null']}")

print("\nRe-evaluating gate...")
passing, failing = 0, []
for f in sorted(OUT.glob("*.json")):
    d = json.loads(f.read_text(encoding="utf-8"))
    try: gf = gate_fails(check_result(d))
    except Exception as e: gf = [{"tag": f"Z-ERR {e}"}]
    if not gf: passing += 1
    else: failing.append((f.stem, sorted({x["tag"][0] for x in gf})))
print(f"GATE-PASSING after mode-derivation: {passing} | still failing: {len(failing)}")
for dt, tags in failing: print("  ", dt, tags)