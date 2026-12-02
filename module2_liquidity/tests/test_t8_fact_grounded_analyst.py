import re
import unittest
from unittest.mock import patch

from llm_analyst import analyze, build_facts
from llm_judge import _flip_liquidity_conclusion, _inflate_exit_times, _same_judge_model


class FakeStore:
    def __init__(self):
        self.calls = []

    def get_market_regime(self, date=""):
        self.calls.append("get_market_regime")
        return {"date": date, "regime": "normal"}

    def compute_portfolio_ladder(self, holdings, participation_cap):
        self.calls.append("compute_portfolio_ladder")
        return {"total_tnd": sum(holdings.values()), "participation_cap": participation_cap}

    def get_exit_card(self, ticker, order_tnd, participation_cap):
        self.calls.append("get_exit_card")
        return {"ticker": ticker, "order_tnd": order_tnd, "sessions_p90": 3}

    def list_sector_alternatives(self, ticker):
        self.calls.append("list_sector_alternatives")
        return {"ticker": ticker, "peers": []}


class TestFactGroundedAnalyst(unittest.TestCase):
    def test_build_facts_calls_all_tools_directly(self):
        store = FakeStore()
        facts, trace = build_facts(
            store, {"holdings": {"AAA": 1000}, "participation_cap": 0.1}
        )

        self.assertEqual(
            store.calls,
            ["get_market_regime", "compute_portfolio_ladder", "get_exit_card", "list_sector_alternatives"],
        )
        self.assertEqual(len(trace), 4)
        self.assertEqual(facts["portfolio"]["holdings"], {"AAA": 1000.0})

    def test_analyst_uses_one_text_call_when_facts_are_grounded(self):
        store = FakeStore()
        with patch("llm_analyst.RiskDataStore", return_value=store), patch(
            "llm_analyst.generate_text", return_value=("Risk is moderate.", "ollama/test")
        ) as generate:
            result = analyze({"holdings": {"AAA": 1000}})

        self.assertTrue(result["numeric_ok"])
        self.assertEqual(result["tool_calls"], 4)
        generate.assert_called_once()

    def test_analyst_makes_at_most_one_repair_call(self):
        store = FakeStore()
        with patch("llm_analyst.RiskDataStore", return_value=store), patch(
            "llm_analyst.generate_text",
            side_effect=[("Unsupported value 987654.", "ollama/test"), ("Corrected memo.", "ollama/test")],
        ) as generate:
            result = analyze({"holdings": {"AAA": 1000}})

        self.assertTrue(result["numeric_ok"])
        self.assertEqual(generate.call_count, 2)

    def test_judge_perturbations_flip_conclusion_and_scale_exit_times(self):
        memo = "The portfolio is liquid; estimated exit takes 5 sessions and 20 sessions."
        flipped = _flip_liquidity_conclusion(memo)
        scaled = _inflate_exit_times(memo)

        self.assertEqual(["5", "20"], re.findall(r"\d+", flipped))
        self.assertIn("illiquid", flipped.lower())
        self.assertIn("50 sessions", scaled)
        self.assertIn("200 sessions", scaled)

    def test_same_generator_and_judge_is_explicitly_detected(self):
        self.assertTrue(_same_judge_model("ollama/gemma3:4b", "gemma3:4b", "ollama"))
        self.assertFalse(_same_judge_model("ollama/gemma3:4b", "qwen2.5:7b", "ollama"))


if __name__ == "__main__":
    unittest.main()
