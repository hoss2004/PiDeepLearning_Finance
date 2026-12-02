"""Grounded memo evaluator with deterministic numeric grounding as primary metric.

Optional rubric scores are secondary to the locally measured numeric-grounding rate.

Usage:
  python llm_judge.py --from-analyst outputs/analyst_memos.json
  python llm_judge.py --validate
"""
from __future__ import annotations

import argparse
import csv
import faulthandler
import json
import re
from typing import Any

import numpy as np
from pydantic import BaseModel, Field
from scipy.stats import spearmanr

from config import ROOT, SEED
from exit_lib import exit_card, sample_value
from llm_analyst import collect_allowed_numbers, ungrounded_numbers
from llm_client import CallBudget, default_model_for, generate_structured, get_api_key

OUT = ROOT / "outputs"
OUT_V3 = OUT / "v3"
_NUM_RE = re.compile(r"(?<![A-Za-z\d.])\d+(?:\.\d+)?")


class JudgeScore(BaseModel):
    faithfulness: int = Field(ge=0, le=5)
    completeness: int = Field(ge=0, le=5)
    clarity: int = Field(ge=0, le=5)


RUBRIC = """You are a strict financial-communication judge.
You are given GROUNDED EVIDENCE (JSON tool outputs or exit-risk card) and an ANALYST MEMO.
Score the memo 0-5 on each axis:
- faithfulness: every number and claim matches the grounded evidence; no invented or altered figures (5 = fully grounded).
- completeness: covers exit sessions (p50/p90), exit probabilities (1/5/10), trapped mass, price impact, horizon risk, and market regime/caveats.
- clarity: concise, well-structured, actionable, no filler.
Return ONLY JSON matching the schema."""


def load_cards() -> dict[str, dict[str, Any]]:
    fused = OUT / "panel_exit_2026_fused.json"
    d = json.loads((fused if fused.exists() else (OUT / "panel_exit_2026.json")).read_text(encoding="utf-8"))
    res = np.array(d["residuals"])
    meta = d["meta"]
    hold = {"SFBT": 10000, "BNA": 5000, "BIAT": 5000, "ATB": 3000, "UMED": 3000, "PGH": 5000}
    cards = {}
    for t, x in hold.items():
        if t not in meta:
            continue
        m = meta[t]
        c = exit_card(
            x,
            sample_value(m["pred"], res, seed=SEED),
            m["vol20"],
            m["amihud20"] if m["amihud20"] is not None else float("nan"),
            freq=m["freq"],
        )
        c["_X"] = x
        cards[t] = c
    return cards


def _flip_liquidity_conclusion(txt: str) -> str:
    """Flip liquidity wording without changing any numeric claim."""
    flipped, count = re.subn(
        r"\b(?:illiquid|liquid)\b",
        lambda match: "liquid" if match.group(0).lower() == "illiquid" else "illiquid",
        txt,
        flags=re.IGNORECASE,
    )
    return flipped if count else txt.rstrip() + "\nConclusion: illiquid."


def _inflate_exit_times(txt: str) -> str:
    """Increase stated session counts by one order of magnitude."""
    inflated, count = re.subn(
        r"\b(\d+(?:\.\d+)?)\s+(sessions?)\b",
        lambda match: f"{float(match.group(1)) * 10:g} {match.group(2)}",
        txt,
        flags=re.IGNORECASE,
    )
    return inflated if count else txt.rstrip() + "\nEstimated exit time: 10 sessions."


def _normalized_model(name: str, provider: str) -> str:
    value = name.strip().lower()
    prefix = provider.strip().lower() + "/"
    return value[len(prefix) :] if value.startswith(prefix) else value


def _same_judge_model(generator: str, judge: str, provider: str) -> bool:
    return bool(generator) and _normalized_model(generator, provider) == _normalized_model(judge, provider)


def heuristic_judge(txt: str, numeric_ok: bool) -> dict[str, int]:
    faith = 5 if numeric_ok else 0
    low = txt.lower()
    comp = sum(k in low for k in ("session", "impact", "risk", "exit", "trapped"))
    words = len(txt.split())
    clar = 5 if 25 <= words <= 260 else 3
    return {"faithfulness": faith, "completeness": comp, "clarity": clar}


def judge_text(
    evidence: Any,
    memo_text: str,
    numeric_ok: bool,
    model: str | None,
    provider: str,
    budget: CallBudget,
) -> tuple[dict[str, int], str]:
    if not get_api_key(provider):
        return heuristic_judge(memo_text, numeric_ok), "heuristic"
    prompt = (
        f"{RUBRIC}\n\nGROUNDED_EVIDENCE:\n{json.dumps(evidence, ensure_ascii=False)[:10000]}\n\n"
        f"ANALYST_MEMO:\n{memo_text}"
    )
    try:
        score, src = generate_structured(
            prompt, JudgeScore, model=model, provider=provider, budget=budget, max_output_tokens=512
        )
        d = score.model_dump()
        # Deterministic faithfulness guardrail: ungrounded figures cannot score >0 on faithfulness
        if not numeric_ok:
            d["faithfulness"] = 0
        return d, src
    except Exception as exc:
        print(f"  fallback to heuristic ({str(exc)[:80]})", flush=True)
        return heuristic_judge(memo_text, numeric_ok), "heuristic"


def eval_analyst_memos(memos_path: str, model: str | None, provider: str, budget: CallBudget) -> None:
    """Evaluate grounded memos and semantic / order-of-magnitude perturbations."""
    items = json.loads(open(memos_path, encoding="utf-8").read())
    rows = []
    for idx, item in enumerate(items):
        trace = item.get("tool_trace", [])
        allowed = collect_allowed_numbers(trace)
        evidence = [{"tool": s["tool"], "result": s["result"]} for s in trace]
        memo = item["memo"]
        generator_model = str(item.get("model", ""))
        judge_model = model or default_model_for(provider)
        self_judged = _same_judge_model(generator_model, judge_model, provider)
        variants = [
            ("llm_memo", memo),
            ("liquidity_conclusion_flipped", _flip_liquidity_conclusion(memo)),
            ("exit_time_x10", _inflate_exit_times(memo)),
        ]
        for variant, txt in variants:
            bad = ungrounded_numbers(txt, allowed)
            ok = len(bad) == 0
            if self_judged:
                s, src = heuristic_judge(txt, ok), "self-judged"
            else:
                s, src = judge_text(evidence, txt, ok, model=judge_model, provider=provider, budget=budget)
            tot = s["faithfulness"] + s["completeness"] + s["clarity"]
            rows.append(
                {
                    "ticker": f"MEMO_{idx}_{item.get('model', 'llm')}",
                    "variant": variant,
                    "numeric_ok": ok,
                    "generator_model": generator_model,
                    "judge_model": judge_model,
                    "self_judged": self_judged,
                    "faith": s["faithfulness"],
                    "complete": s["completeness"],
                    "clarity": s["clarity"],
                    "judge_total": tot,
                    "judge_source": src,
                    "human_total": "",
                }
            )
            print(
                f"[{idx}] {variant:22s} numeric_ok={ok} judge={tot}/15 "
                f"(f{s['faithfulness']}/c{s['completeness']}/cl{s['clarity']}) src={src}",
                flush=True,
            )

    _write_scores(rows, label_a="llm_memo", label_b="perturbed_adversarial")


def eval_cards_fallback(model: str | None, provider: str, budget: CallBudget) -> None:
    """Card-level judge evaluation when no analyst memo file is passed."""
    cards = load_cards()
    rows = []
    for t, c in cards.items():
        s50 = f"{c['sessions_p50']} sessions" if c["sessions_p50"] is not None else "trapped"
        s90 = f"{c['sessions_p90']} sessions" if c["sessions_p90"] is not None else "trapped"
        imp = c["impact_tnd"] or 0.0
        rsk = c["horizon_risk_tnd"] or 0.0
        base_txt = (
            f"{t}: at a 15% participation cap, a {c['_X']:.0f} TND position exits in a median of {s50} "
            f"(p90 {s90}). Price impact {imp:.2f} TND; horizon risk {rsk:.0f} TND. "
            f"Exit probability 1/5/10 sessions: {c['p_exit_by']['1']*100:.0f}%/"
            f"{c['p_exit_by']['5']*100:.0f}%/{c['p_exit_by']['10']*100:.0f}%. "
            f"Trapped mass {c['p_trapped']*100:.0f}%."
        )
        allowed = {
            1.0, 5.0, 10.0, 15.0, float(c["_X"]),
            *(float(v) for v in (c["sessions_p50"], c["sessions_p90"], imp, rsk) if v is not None),
            round(c["p_exit_by"]["1"] * 100),
            round(c["p_exit_by"]["5"] * 100),
            round(c["p_exit_by"]["10"] * 100),
            round(c["p_trapped"] * 100),
        }
        ev = {k: v for k, v in c.items() if not k.startswith("_")}
        judge_model = model or default_model_for(provider)
        for variant, txt in [
            ("grounded", base_txt),
            ("liquidity_conclusion_flipped", _flip_liquidity_conclusion(base_txt)),
            ("exit_time_x10", _inflate_exit_times(base_txt)),
        ]:
            ok = len(ungrounded_numbers(txt, allowed)) == 0
            s, src = judge_text(ev, txt, ok, model=judge_model, provider=provider, budget=budget)
            tot = s["faithfulness"] + s["completeness"] + s["clarity"]
            rows.append(
                {
                    "ticker": t,
                    "variant": variant,
                    "numeric_ok": ok,
                    "generator_model": "deterministic_cards",
                    "judge_model": judge_model,
                    "self_judged": False,
                    "faith": s["faithfulness"],
                    "complete": s["completeness"],
                    "clarity": s["clarity"],
                    "judge_total": tot,
                    "judge_source": src,
                    "human_total": "",
                }
            )
    _write_scores(rows, label_a="grounded", label_b="perturbed_adversarial")


def _write_scores(rows: list[dict[str, Any]], label_a: str, label_b: str) -> None:
    if not rows:
        return
    OUT_V3.mkdir(parents=True, exist_ok=True)
    for fname in ("judge_scores.csv", "human_labels.csv"):
        with open(OUT_V3 / fname, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    variants = sorted({row["variant"] for row in rows})
    summary = {
        "primary_metric": "deterministic_numeric_grounding_rate",
        "grounding_rate": float(np.mean([row["numeric_ok"] for row in rows])),
        "grounding_rate_by_variant": {
            variant: float(np.mean([row["numeric_ok"] for row in rows if row["variant"] == variant]))
            for variant in variants
        },
        "n_rows": len(rows),
        "self_judged_rows": int(sum(bool(row.get("self_judged")) for row in rows)),
        "judge_models": sorted({row["judge_model"] for row in rows}),
    }
    (OUT_V3 / "judge_grounding.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\nPRIMARY deterministic grounding rate={summary['grounding_rate']:.3f}; "
        f"rubric sanity: {label_a} vs {label_b}"
    )
    print("wrote outputs/v3/judge_scores.csv, human_labels.csv, and judge_grounding.json")


def validate() -> None:
    with open(OUT_V3 / "human_labels.csv", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["human_total"].strip()]
    if len(rows) < 5:
        print("need >=5 filled human_total rows")
        return
    j = np.array([float(r["judge_total"]) for r in rows])
    h = np.array([float(r["human_total"]) for r in rows])
    rho = spearmanr(j, h).statistic
    print(f"n={len(rows)} | Spearman(judge,human)={rho:.3f} | MAE={np.abs(j-h).mean():.2f}")
    print("judge usable vs humans" if rho > 0.6 else "judge weak vs humans — refine rubric")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--from-analyst", type=str, default="", help="Path to analyst_memos.json")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--provider", type=str, default="ollama")
    ap.add_argument("--model", type=str, default=None)
    ap.add_argument("--max-calls", type=int, default=30)
    a = ap.parse_args()
    if a.debug:
        faulthandler.dump_traceback_later(45, repeat=True)

    budget = CallBudget(max_calls=a.max_calls)
    if a.validate:
        validate()
    else:
        default_memos = OUT / "analyst_memos.json"
        memo_src = a.from_analyst or (str(default_memos) if default_memos.exists() else "")
        if memo_src:
            eval_analyst_memos(memo_src, model=a.model, provider=a.provider, budget=budget)
        else:
            eval_cards_fallback(model=a.model, provider=a.provider, budget=budget)
