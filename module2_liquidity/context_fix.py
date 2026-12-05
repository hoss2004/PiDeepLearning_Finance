"""Drop-in replacements for the VLM-row part of extract_context.py.
Fixes: missing -> NaN (never 0), flows normalised by a real market value (never by 1.0),
empty abbreviated shells flagged, breadth counts validated."""
import numpy as np
import pandas as pd

KEY_FIELDS = ["listed_count", "advancers_count", "decliners_count", "tunindex_var_pct",
              "opcvm_buy_tnd", "opcvm_sell_tnd", "foreign_buy_tnd", "foreign_sell_tnd"]


def _f(x):
    return np.nan if x is None else float(x)


def _net(buy, sell):
    return float(buy - sell) if (buy is not None and sell is not None) else np.nan


def vlm_row(c) -> dict:
cd /c/dev/PiDeepLearning_Finance/module2_liquidity

cat > subtotal_fix.py <<'PYEOF'
"""Fix ONE misread integer in a sector block using the printed sector subtotal (deterministic, no LLM)."""
PAIRS = [("6","8"),("9","0"),("1","7"),("3","8"),("5","6")]
CONF = {}
for a, b in PAIRS:
    CONF.setdefault(a, set()).add(b); CONF.setdefault(b, set()).add(a)

def candidates(n):
    s, out = str(n), set()
    for i in range(len(s) + 1):                      # dropped digit
        for d in "0123456789":
            c = s[:i] + d + s[i:]
            if c[0] != "0": out.add(int(c))
    for i, ch in enumerate(s):                       # confusion-pair substitution
        for r in CONF.get(ch, ()):
            c = s[:i] + r + s[i+1:]
            if c[0] != "0": out.add(int(c))
    for i in range(len(s)):                          # spurious extra digit
        c = s[:i] + s[i+1:]
        if c and c[0] != "0": out.add(int(c))
    out.discard(n)
    return out

def fix_by_subtotal(values, subtotal):
    """Return (fixed_values, status). Fixes only if exactly one single-cell candidate reconciles the sum."""
    if sum(values) == subtotal:
        return values, "already_ok"
    sols = [(i, c) for i, v in enumerate(values) for c in candidates(v)
            if sum(values) - v + c == subtotal]
    if len(sols) == 1:
        i, c = sols[0]
        fixed = list(values); fixed[i] = c
        return fixed, f"fixed cell {i}: {values[i]} -> {c}"
    return values, f"unresolved ({len(sols)} candidate fixes)"

if __name__ == "__main__":
    print(fix_by_subtotal([9, 26, 91, 77], 233))
    print(fix_by_subtotal([82161, 27599, 692741, 372231], 1174732))
    print(fix_by_subtotal([82161, 27599, 692741, 372281], 1174732))
    print(fix_by_subtotal([9, 2, 91, 77], 233))
