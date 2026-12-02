"""Normalize the 117 saved JSONs (fill missing keys, coerce string numbers),
then re-report the gate. Free, no API calls. Run: python patch_jsons.py
"""
import json
from pathlib import Path
from self_heal import check_result, gate_fails, OUT

ROW_KEYS = ["row_type", "sector", "mnemo", "compar", "group", "mode",
            "trades", "qty", "value_tnd", "close", "change_pct", "vwap"]
passing, failing, patched_files = 0, [], 0

for f in sorted(OUT.glob("*.json")):
    d = json.loads(f.read_text(encoding="utf-8"))
    changed = False
    for r in d.get("p22", {}).get("rows", []):
        for k in ROW_KEYS:                       # rows that OMITTED a key -> null
            if k not in r:
                r[k] = None; changed = True
        if isinstance(r.get("group"), str) and r["group"].strip().isdigit():
            r["group"] = int(r["group"]); changed = True
        for c in ("trades", "qty"):
            v = r.get(c)
            if isinstance(v, str) and v.strip().replace(" ", "").isdigit():
                r[c] = int(v.replace(" ", "")); changed = True
        v = r.get("value_tnd")
        if isinstance(v, str):
            try: r["value_tnd"] = float(v.replace(" ", "").replace(",", ".")); changed = True
            except ValueError: pass
    for g in d.get("p7", {}).get("groups", []):
        if isinstance(g.get("group"), str) and g["group"].strip().isdigit():
            g["group"] = int(g["group"]); changed = True
    if changed:
        f.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
        patched_files += 1
    try: gf = gate_fails(check_result(d))
    except Exception as e: gf = [{"tag": f"Z-ERR {e}"}]
    if not gf: passing += 1
    else: failing.append((f.stem, sorted({x["tag"][0] for x in gf})))

print(f"files patched: {patched_files}")
print(f"GATE-PASSING after patch: {passing} | still failing: {len(failing)}")
for dt, tags in failing: print("  ", dt, tags)