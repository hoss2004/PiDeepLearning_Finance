import unittest

import pandas as pd

from build_panel import select_gate_passing_rows


class TestV3PanelSelection(unittest.TestCase):
    def test_only_gate_dates_and_verified_flags_are_kept_without_imputation(self):
        source = pd.DataFrame(
            [
                {"date": "2026-10-26", "isin": "TN1", "ticker": "AAA", "trades": None, "qty": 0},
                {"date": "2026-10-27", "isin": "TN2", "ticker": "BBB", "trades": None, "qty": 8},
            ]
        )
        panel = select_gate_passing_rows(
            source,
            {"2026-10-27"},
            {("2026-10-27", "BBB"): True},
        )

        self.assertEqual(panel["ticker"].tolist(), ["BBB"])
        self.assertTrue(panel.loc[0, "row_verified"])
        self.assertEqual(panel.loc[0, "qty"], 8)
        self.assertTrue(pd.isna(panel.loc[0, "trades"]))


if __name__ == "__main__":
    unittest.main()
