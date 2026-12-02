"""Diagnostic: show exactly why Check E fails for one date.
Run: python diag_check_e.py 2026-04-02
"""
import json, sys
from pathlib import Path

DATE = sys.argv[1] if len(sys.argv) > 1 else "2026-04-02"
p = Path("data/extracted") / f"{DATE}.json"
if not p.exists():
    print(f"File not found: {p}")
    sys.exit(1)

d = json.loads(p.read_text(encoding="utf-8"))
rows = d["p22"]["rows"]
stocks = [r for r in rows if r["row_type"] == "stock"]
p7_groups = {x["group"]: x for x in d["p7"]["groups"]}

print(f"=== Diagnostic for {DATE} ===")
print(f"Total stocks extracted: {len(stocks)}")
print()

for k in (11, 99, 12):
    if k not in p7_groups:
        continue
    mem = [r for r in stocks if r.get("group") == k]
    print(f"Group {k}:")
    print(f"  Stocks assigned: {len(mem)}")
    print(f"  Extracted sum (value_tnd): {sum(r.get('value_tnd') or 0 for r in mem):.0f}")
    print(f"  Page 7 says (value_tnd): {p7_groups[k].get('value_tnd') or 0}")
    print(f"  Difference: {sum(r.get('value_tnd') or 0 for r in mem) - (p7_groups[k].get('value_tnd') or 0):.0f}")
    print(f"  Sample stocks:")
    for r in mem[:5]:
        print(f"    {r.get('mnemo'):8s} trades={r.get('trades')} qty={r.get('qty')} value={r.get('value_tnd')}")
    print()

# Also show stocks with no group assigned
no_group = [r for r in stocks if r.get("group") is None]
if no_group:
    print(f"Stocks with no group assigned: {len(no_group)}")
    for r in no_group[:10]:
        print(f"  {r.get('mnemo')}")