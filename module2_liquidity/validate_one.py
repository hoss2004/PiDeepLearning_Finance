# validate_one.py
import json, sys
from pathlib import Path
DATE = sys.argv[1] if len(sys.argv) > 1 else "2026-10-27"
d = json.loads((Path("data/extracted") / f"{DATE}.json").read_text(encoding="utf-8"))
rows = d["p22"]["rows"]
stocks = [r for r in rows if r["row_type"] == "stock"]
subs   = [r for r in rows if r["row_type"] == "sector_subtotal"]
tot    = next((r for r in rows if r["row_type"] == "total"), None)
n = lambda x: 0 if x in (None, "") else x
fails = []
def chk(tag, a, b):
    if abs(a - b) > max(1, 1e-6 * abs(b)): fails.append(f"{tag}: sum={a} expected={b}")

for s in subs:                                                    # A: stocks -> sector subtotal
    mem = [r for r in stocks if r.get("sector") == s.get("sector")]
    for c in ("trades", "qty", "value_tnd"):
        chk(f"sector {s['sector']} {c}", sum(n(r[c]) for r in mem), n(s[c]))
if tot:
    for c in ("trades", "qty", "value_tnd"):                      # B: subtotals -> TOTAL (expected to fail: missing subtotals)
        chk(f"subtotals->TOTAL {c}", sum(n(s[c]) for s in subs), n(tot[c]))
g = {x["group"]: x for x in d["p7"]["groups"]}
if tot:
    for c in ("trades", "qty", "value_tnd"):                      # C: TOTAL vs p7 groups 11+99+12
        chk(f"TOTAL vs p7(11+99+12) {c}", n(tot[c]), sum(n(g[k][c]) for k in (11, 99, 12) if k in g))
    chk("p7 Total vs p2 value", n(g.get(0, {}).get("value_tnd", 0)), n(d["p2"]["market_principal"]["value_tnd"]))
for k in (11, 99, 12):                                            # E: per-group stock sums (THE gate)
    if k in g:
        mem = [r for r in stocks if r.get("group") == k]
        for c in ("trades", "qty", "value_tnd"):
            chk(f"group {k} {c}", sum(n(r[c]) for r in mem), n(g[k][c]))

mn = [(r.get("mnemo") or "?") for r in stocks]
print(f"stocks={len(stocks)} subtotals={len(subs)} total={'yes' if tot else 'NO'}")
print("mnemos:", " ".join(mn))
print("duplicate mnemos:", sorted({m for m in mn if mn.count(m) > 1}) or "none")
print(f"null-sector stocks ({sum(1 for r in stocks if not r.get('sector'))}):",
      [r.get("mnemo") for r in stocks if not r.get("sector")])
print(f"zero-trade stocks ({sum(1 for r in stocks if n(r['trades']) == 0)}):",
      [r.get("mnemo") for r in stocks if n(r["trades"]) == 0])
print("FAILURES:" if fails else "ALL SUM CHECKS PASSED ✅")
for f in fails: print("  -", f)