import sys
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np

SITE = Path(__file__).resolve().parent
if str(SITE) not in sys.path:
    sys.path.insert(0, str(SITE))

from investiq.http import HTTPException
from liquidite_engine import LiquiditeEngine, exit_card
from liquidite_router import api_liquidite_analyser, api_liquidite_analyser_ia


class LiquiditeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = LiquiditeEngine()

    def test_isin_selection_returns_portfolio_ladder_and_position_metrics(self):
        instrument = self.engine.by_ticker["SFBT"]
        result = api_liquidite_analyser(
            {
                "positions": [{"isin": instrument["isin"], "amount_tnd": 10000}],
                "participation_cap": 0.1,
            }
        )

        self.assertEqual(set(result["ladder_pct"]), {"1", "5", "10"})
        self.assertEqual(result["positions"][0]["ticker"], "SFBT")
        self.assertGreaterEqual(result["ladder_pct"]["10"], result["ladder_pct"]["1"])
        self.assertIn("p_exit", result["positions"][0])

    def test_invalid_amount_is_reported_as_client_error(self):
        instrument = self.engine.by_ticker["SFBT"]
        with self.assertRaises(HTTPException) as error:
            api_liquidite_analyser(
                {
                    "positions": [{"isin": instrument["isin"], "amount_tnd": 0}],
                    "participation_cap": 0.1,
                }
            )

        self.assertEqual(error.exception.status_code, 422)

    def test_invalid_participation_cap_is_reported_as_client_error(self):
        instrument = self.engine.by_ticker["SFBT"]
        with self.assertRaises(HTTPException) as error:
            api_liquidite_analyser(
                {
                    "positions": [{"isin": instrument["isin"], "amount_tnd": 10000}],
                    "participation_cap": 0.2,
                }
            )

        self.assertEqual(error.exception.status_code, 422)

    def test_ai_endpoint_repairs_ungrounded_numbers_and_returns_a_memo(self):
        instrument = self.engine.by_ticker["SFBT"]
        with patch(
            "liquidite_ai.llm_analyst.generate_text",
            side_effect=[
                ("Le portefeuille sortira en 9999 séances.", "ollama/gemma3:4b"),
                (
                    "Le p90 et la médiane de sortie de SFBT méritent une attention particulière.",
                    "ollama/gemma3:4b",
                ),
            ],
        ) as generate_text:
            result = api_liquidite_analyser_ia(
                {
                    "positions": [{"isin": instrument["isin"], "amount_tnd": 10000}],
                    "participation_cap": 0.1,
                }
            )

        self.assertIn("### Vue d'ensemble", result["memo"])
        self.assertIn("délai habituel", result["memo"])
        self.assertNotIn("p50", result["memo"].lower())
        self.assertNotIn("p90", result["memo"].lower())
        self.assertNotIn("médiane", result["memo"].lower())
        self.assertIn("délai prudent", result["report"]["interpretation"].lower())
        self.assertIn("délai habituel", result["report"]["interpretation"].lower())
        self.assertNotIn("p50", str(result["report"]).lower())
        self.assertNotIn("p90", str(result["report"]).lower())
        self.assertEqual(result["report"]["positions"][0]["ticker"], "SFBT")
        self.assertIn("usual_delay_sessions", result["report"]["positions"][0])
        self.assertTrue(result["numeric_ok"])
        self.assertEqual(result["model"], "ollama/gemma3:4b")
        self.assertNotIn("tool_trace", result)
        self.assertEqual(generate_text.call_count, 2)

    def test_exit_card_handles_unexitable_samples_without_quantile_warning(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            card = exit_card(
                1_000_000_000,
                np.array([0.0, 0.0, 1.0, 1.0]),
                0.02,
                float("nan"),
                0.1,
                1.0,
            )

        self.assertIsNone(card["sessions_p90"])
        self.assertEqual(card["p_exit"]["10"], 0.0)
        self.assertIsNone(card["horizon_risk_tnd"])


if __name__ == "__main__":
    unittest.main()
