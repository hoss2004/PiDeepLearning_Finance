"""
Repair misread integer cells in a column (e.g. trades) using the *page-7 total* as the trusted anchor.
Sector subtotals are themselves OCR-read and can be wrong, so they are only used as hints.

sectors : {name: {"values": [ints], "subtotal": int}}   values in table order, subtotal as read by OCR
total   : trusted total for the whole column (page 7, groups 11+12+99)
Returns (fixed_sectors, log). Refuses (returns unchanged + reason) whenever the answer is not unique.
"""
from itertools import product
from subtotal_fix import candidates

def _cell_fixes(values, delta, max_cells=2):
    """All ways to change <=max_cells cells (via OCR-plausible candidates) so the sum rises by `delta`."""
    sols = []
    for i, v in enumerate(values):
        for c in candidates(v):
            if c - v == delta: sols.append({i: c})
    if max_cells >= 2 and not sols:
        for i in range(len(values)):
            for j in range(i + 1, len(values)):
                for ci in candidates(values[i]):
                    for cj in candidates(values[j]):
                        if (ci - values[i]) + (cj - values[j]) == delta: sols.append({i: ci, j: cj})
    return sols

def repair_with_totals(sectors, total):
    log = []
    read_sum = sum(sum(s["values"]) for s in sectors.values())
    C = total - read_sum                                   # total cell error still to explain
    if C == 0:
        return sectors, ["cells already add up to the trusted total (subtotal errors, if any, are ignored)"]
    bad = [n for n, s in sectors.items() if sum(s["values"]) != s["subtotal"]]
    if not bad:
        return sectors, [f"total off by {C} but every sector subtotal matches: refuse"]
    # hypotheses per bad sector: cells off by -e (subtotal right), by 0 (cells right, subtotal wrong),
    # or FREE (both wrong): at most ONE sector may be FREE and it absorbs the remainder of the total
    opts = []
    for n in bad:
        e = sum(sectors[n]["values"]) - sectors[n]["subtotal"]
        opts.append(sorted({-e, 0}) + [None])
    plans = []
    for combo in product(*opts):
        if sum(c is None for c in combo) > 1: continue
        fixed_part = sum(c for c in combo if c is not None)
        if None in combo:
            combo = tuple(C - fixed_part if c is None else c for c in combo)
        elif fixed_part != C:
            continue
        if sum(combo) == C and combo not in plans: plans.append(combo)
    results = []
    for combo in plans:
        fixes, ok = {}, True
        for n, d in zip(bad, combo):
            if d == 0: continue
            sols = _cell_fixes(sectors[n]["values"], d)
            if len(sols) != 1: ok = False; break
            fixes[n] = sols[0]
        if ok: results.append(fixes)
    if len(results) != 1:
        return sectors, [f"unresolved: {len(results)} consistent plans (bad sectors: {bad})"]
    out = {n: {"values": list(s["values"]), "subtotal": s["subtotal"]} for n, s in sectors.items()}
    for n, f in results[0].items():
        for i, c in f.items():
            log.append(f"{n}: cell {i} {out[n]['values'][i]} -> {c}")
            out[n]["values"][i] = c
    return out, log

if __name__ == "__main__":
    # REAL numbers, 27/10/2026, trades column. Agro subtotal was ALSO misread (239 instead of 233).
    S = {
      "AGRO":      {"values": [9, 26, 91, 77],                    "subtotal": 239},
      "ASSURANCE": {"values": [1, 5, 3, 0, 108, 8, 10],           "subtotal": 135},
      "AUTO":      {"values": [41, 1],                            "subtotal": 42},
    }
    TOTAL = 233 + 135 + 42       # stands in for the trusted page-7 total of these three sectors
    print("1) cell wrong AND subtotal wrong:", repair_with_totals(S, TOTAL)[1])

    S2 = {k: dict(v) for k, v in S.items()}; S2["AGRO"] = {"values": [39, 26, 91, 77], "subtotal": 239}
    print("2) cells right, only subtotal wrong:", repair_with_totals(S2, TOTAL)[1])

    S3 = {k: dict(v) for k, v in S.items()}; S3["AGRO"] = {"values": [9, 26, 91, 77], "subtotal": 233}
    print("3) cell wrong, subtotal right:", repair_with_totals(S3, TOTAL)[1])

    S4 = {k: dict(v) for k, v in S.items()}; S4["AGRO"] = {"values": [9, 2, 91, 77], "subtotal": 239}
    print("4) two cells wrong, subtotal wrong (must refuse or find unique):", repair_with_totals(S4, TOTAL)[1])
