"""Score extracted links against the hand labels (extract/gold/jort_gold.jsonl).

    python -m ownership.collector.extract.evaluate --gold extract/gold/jort_gold.jsonl --pred runs/qwen3_14b/relations.jsonl [--errors errs.csv]
    python -m ownership.collector.extract.evaluate --gold ... --pred runs/a/relations.jsonl runs/b/relations.jsonl     (side by side)

A predicted link matches a gold link when the relation is the same and the subject and object names match
(accents, case, punctuation, legal forms and titles ignored; fuzzy token match). Names given in the notice header (the
company name and its acronym, "Société Tunisienne d'émail" / "SOTEMAIL") and the gold `aliases` count as one name.
A seller row (X shareholder_of Y, action sold / ended) is `redundant`, not a false link, when a gold buyer row already
has X as counterparty (the rules put the seller there); so is the inverse of a gold link (X shareholder_of Y next to a gold
Y subsidiary_of X: the same fact from the other side, reports). role is scored on director_of / auditor_of only (a function). Only links that pass the checks of
extract/run.py (quote found in the text, valid values) count as predictions; `--all` counts every link.
Reported: precision / recall / F1 (links), strict F1 (+ same action), per relation; on matched links the share with the
right action, role, counterparty, on_behalf_of, numbers, date, registry id; false links on texts without any link
(made-up links); quote failure rate; seconds per notice.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from rapidfuzz import fuzz

from ownership.collector.extract.run import fold, latest  # noqa: E402

DROP = {"societe", "ste", "sa", "s", "a", "sarl", "suarl", "r", "l", "la", "le", "les", "de", "des", "du", "d", "l",
        "et", "m", "mr", "mme", "monsieur", "madame", "mlle", "maitre", "sas", "en", "liquidation", "anonyme",
        "responsabilite", "limitee", "the", "company", "co"}


def name_key(s: str) -> str:
    t = re.sub(r"[^a-z0-9]+", " ", fold(s or ""))
    return " ".join(w for w in t.split() if w not in DROP)


def same_name(a: str, b: str, groups: list[list[str]] | None = None) -> bool:
    if groups and _plain_same(a, b) is False:
        return any(any(_plain_same(a, x) for x in g) and any(_plain_same(b, x) for x in g) for g in groups)
    return _plain_same(a, b)


def _plain_same(a: str, b: str) -> bool:
    ka, kb = name_key(a), name_key(b)
    if not ka or not kb:
        return False
    if ka == kb:
        return True
    return fuzz.token_set_ratio(ka, kb) >= 88 or (min(len(ka), len(kb)) >= 4 and (ka in kb or kb in ka))


def header_names(text: str) -> list[str]:
    """Lines of the notice header (before the first body line): company name, acronym, legal form. Report items: the
    company of the [document: ...] line and the name lines among the document's first lines."""
    if (text or "").startswith("[document:"):
        m = re.match(r"\[document: ([^|\]]+)", text)
        out = [m.group(1).strip()] if m else []
        fl = re.search(r"\[first lines of the document: ([^\]]*)\]", text)
        for seg in (fl.group(1).split(" | ") if fl else []):
            t = seg.strip(" -«»\"'")
            if t and len(t) < 90 and not re.search(r"avis|etats? financ|siege|publie|rapport|page|\d{3}|capital|tel|resolution"
                                                     r"|presentation|denomination|informations|projet|audit|ernst|deloitte|cabinet|member|boulevard|\brue\b|tableau"
                                                     r"|oect|chacune|\bmf\b|tunis\s*$", fold(t)):
                out.append(re.sub(r"(?i)^soci[ée]t[ée]\s+", "", t))
        return out
    out = []
    for line in (text or "").splitlines()[:10]:
        t = line.strip().strip("#").strip(" *_-")
        if not t:
            continue
        if re.search(r"capital|\brc\b|r\.c|siege|matricule|identifiant|suivant|suite|aux termes|avis|^\d|\bmf\b", fold(t)) \
                or len(t) > 120:
            break
        out.append(t)
    return out


def id_key(s) -> str:
    return re.sub(r"[^0-9A-Z]", "", str(s or "").upper())


def same_id(a, b) -> bool:
    ka, kb = id_key(a), id_key(b)
    if not ka and not kb:
        return True
    if not ka or not kb:
        return False
    core = lambda k: re.match(r"[A-Z]?\d+[A-Z]?", k).group(0) if re.match(r"[A-Z]?\d+[A-Z]?", k) else k
    return ka == kb or core(ka) == core(kb) or ka.lstrip("0") == kb.lstrip("0")


def num_eq(a, b) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    return abs(float(a) - float(b)) <= max(0.01, 0.005 * abs(float(b)))


def match(gold: list[dict], pred: list[dict], groups: list[list[str]] | None = None):
    """Greedy one-to-one matching, best name similarity first. Returns [(g, p)], unmatched gold, unmatched pred."""
    cands = []
    for i, g in enumerate(gold):
        for j, p in enumerate(pred):
            if g["relation"] != p.get("relation"):
                continue
            if same_name(g["subject"], p.get("subject") or "", groups) and same_name(g["object"], p.get("object") or "", groups):
                sc = fuzz.token_set_ratio(name_key(g["subject"]), name_key(p.get("subject") or "")) \
                    + fuzz.token_set_ratio(name_key(g["object"]), name_key(p.get("object") or "")) \
                    + 50 * (g["action"] == p.get("action")) + 30 * same_name(g.get("role") or "", p.get("role") or "") \
                    + 20 * same_name(g.get("counterparty") or "", p.get("counterparty") or "")
                cands.append((sc, i, j))
    used_g, used_p, pairs = set(), set(), []
    for sc, i, j in sorted(cands, reverse=True):
        if i in used_g or j in used_p:
            continue
        used_g.add(i)
        used_p.add(j)
        pairs.append((gold[i], pred[j]))
    return pairs, [g for i, g in enumerate(gold) if i not in used_g], [p for j, p in enumerate(pred) if j not in used_p]


def redundant_seller(p: dict, gold: list[dict], groups) -> bool:
    return p.get("relation") == "shareholder_of" and p.get("action") in ("sold", "ended") and any(
        g["relation"] == "shareholder_of" and g.get("counterparty") and same_name(g["counterparty"], p.get("subject") or "", groups)
        and same_name(g["object"], p.get("object") or "", groups) for g in gold)


def redundant_inverse(p: dict, gold: list[dict], groups) -> bool:
    """Reports: "TPR shareholder_of ALUCOLOR 99,99 %" next to a gold "ALUCOLOR subsidiary_of TPR" (or the other way round)
    states the same fact from the other side; not a false link."""
    inv = {"shareholder_of": "subsidiary_of", "subsidiary_of": "shareholder_of"}.get(p.get("relation"))
    return bool(inv) and any(
        g["relation"] == inv and same_name(g["subject"], p.get("object") or "", groups)
        and same_name(g["object"], p.get("subject") or "", groups) for g in gold)


ROLE_SCORED = ("director_of", "auditor_of")


def field_checks(g: dict, p: dict, groups=None) -> dict:
    role_ok = g["relation"] not in ROLE_SCORED or (not g.get("role") and not p.get("role")) or \
        fuzz.token_set_ratio(fold(g.get("role") or ""), fold(p.get("role") or "")) >= 80
    return {
        "action": g["action"] == p.get("action"),
        "role": role_ok,
        "counterparty": (not g.get("counterparty") and not p.get("counterparty"))
        or same_name(g.get("counterparty") or "", p.get("counterparty") or "", groups),
        "on_behalf_of": (not g.get("on_behalf_of") and not p.get("on_behalf_of"))
        or same_name(g.get("on_behalf_of") or "", p.get("on_behalf_of") or "", groups),
        "numbers": all(num_eq(p.get(k), g.get(k)) for k in ("pct", "shares", "amount_tnd")),
        "date": (p.get("date") or None) in ([g.get("date")] + list(g.get("date_alt") or [])),
        "ids": same_id(g.get("subject_id"), p.get("subject_id")) and same_id(g.get("object_id"), p.get("object_id")),
    }


def _wall(pred_path: Path):
    """Wall-clock seconds of the run (notebook writes _wall.txt next to relations.jsonl; notices run in parallel)."""
    f = pred_path.with_name("_wall.txt")
    m = re.match(r"(\d+)", f.read_text()) if f.exists() else None
    return int(m.group(1)) if m else None


def evaluate(gold_path: Path, pred_path: Path, use_all: bool = False):
    gl = [json.loads(line) for line in gold_path.read_text(encoding="utf-8").splitlines()]
    gold = {x["id"]: x["relations"] for x in gl}
    groups = {x["id"]: list(x.get("aliases") or []) for x in gl}
    sample = gold_path.with_name(gold_path.name.replace("_gold", "_sample"))   # item texts -> header names
    if sample.exists():
        for line in sample.read_text(encoding="utf-8").splitlines():
            x = json.loads(line)
            if x["id"] in groups and len(h := header_names(x.get("text", ""))) > 1:
                groups[x["id"]].append(h)
    recs = latest(pred_path)
    tp = fp = fn = tp_strict = 0
    per_rel = defaultdict(Counter)
    fields = Counter()
    errors = []
    empty_fp = empty_n = redundant = redundant_inv = 0
    n_pred_all = n_quote_bad = 0
    secs, failed = [], 0
    for nid, g in gold.items():
        rec = recs.get(nid)
        if rec is None or rec.get("error"):
            failed += 1
            pred = []
        else:
            secs.append(rec.get("seconds") or 0)
            n_pred_all += len(rec["relations"])
            n_quote_bad += sum("quote_not_found" in (r.get("flags") or []) for r in rec["relations"])
            pred = [r for r in rec["relations"] if use_all or r.get("ok")]
        grp = groups.get(nid)
        pairs, miss, extra = match(g, pred, grp)
        red = [p for p in extra if redundant_seller(p, g, grp)]
        redundant += len(red)
        inv = [p for p in extra if not any(p is q for q in red) and redundant_inverse(p, g, grp)]
        redundant_inv += len(inv)
        red += inv
        extra = [p for p in extra if not any(p is q for q in red)]
        tp += len(pairs)
        fn += len(miss)
        fp += len(extra)
        if not g:
            empty_n += 1
            empty_fp += bool(extra)
        for gg, pp in pairs:
            per_rel[gg["relation"]]["tp"] += 1
            fc = field_checks(gg, pp, grp)
            fields.update({k: int(v) for k, v in fc.items()})
            tp_strict += fc["action"]
            bad = [k for k, v in fc.items() if not v]
            if bad:
                errors.append({"id": nid, "kind": "wrong_fields:" + ",".join(bad), "gold": json.dumps(gg, ensure_ascii=False),
                               "pred": json.dumps(pp, ensure_ascii=False)})
        for gg in miss:
            per_rel[gg["relation"]]["fn"] += 1
            errors.append({"id": nid, "kind": "missed", "gold": json.dumps(gg, ensure_ascii=False), "pred": ""})
        for pp in extra:
            per_rel[pp.get("relation")]["fp"] += 1
            errors.append({"id": nid, "kind": "extra", "gold": "", "pred": json.dumps(pp, ensure_ascii=False)})
    prf = lambda t, p, n: (t / max(1, t + p), t / max(1, t + n), 2 * t / max(1, 2 * t + p + n))
    p, r, f = prf(tp, fp, fn)
    summary = {
        "model": pred_path.parent.name,        # run folder: one model can run with several settings (thinking on / off)
        "notices": len(gold),
        "failed": failed, "gold_links": tp + fn, "pred_links": tp + fp, "precision": p, "recall": r, "f1": f,
        "f1_strict": prf(tp_strict, fp + tp - tp_strict, fn + tp - tp_strict)[2],
        "redundant_seller_rows": redundant, "redundant_inverse_rows": redundant_inv, "made_up_on_empty": f"{empty_fp}/{empty_n}", "quote_not_found": n_quote_bad / max(1, n_pred_all),
        "s_per_notice": sum(secs) / max(1, len(secs)),
        "notices_per_hour": (lambda w: round(len(gold) * 3600 / w) if w else None)(_wall(pred_path)),
        **{f"ok_{k}": v / max(1, tp) for k, v in sorted(fields.items())},
    }
    rel = pd.DataFrame([{"relation": k, "tp": v["tp"], "fp": v["fp"], "fn": v["fn"]} for k, v in per_rel.items()])
    if len(rel):
        rel["f1"] = 2 * rel.tp / (2 * rel.tp + rel.fp + rel.fn).clip(lower=1)
    return summary, rel, pd.DataFrame(errors)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--pred", required=True, nargs="+", help="relations.jsonl of one or more runs")
    ap.add_argument("--errors", default="", help="CSV of misses / extras / wrong fields (first run only)")
    ap.add_argument("--all", action="store_true", help="count links that failed the checks too")
    a = ap.parse_args()
    rows, rels = [], []
    for i, pth in enumerate(a.pred):
        s, rel, err = evaluate(Path(a.gold), Path(pth), a.all)
        rows.append(s)
        if len(rel):
            rels.append(rel.assign(model=s["model"]))
        if i == 0 and a.errors:
            err.to_csv(a.errors, index=False)
    print(pd.DataFrame(rows).set_index("model").T.to_string(float_format=lambda x: f"{x:.3f}"))
    if rels:
        t = pd.concat(rels).pivot_table(index="relation", columns="model", values="f1")
        print("\nF1 per relation\n" + t.round(3).to_string())


if __name__ == "__main__":
    main()
