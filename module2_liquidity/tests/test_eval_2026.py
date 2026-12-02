import unittest

import numpy as np

from eval_2026 import block_bootstrap_ci, future_hurdle_labels


class TestEval2026Helpers(unittest.TestCase):
    def test_future_hurdle_uses_only_next_horizon(self):
        any_trade, conditional = future_hurdle_labels(
            np.array([3.0, 0.0, 9.0, 0.0, 0.0, 0.0]), 3
        )
        self.assertEqual(any_trade[0], 1.0)
        self.assertAlmostEqual(conditional[0], np.log1p(9.0))
        self.assertTrue(np.isnan(any_trade[-1]))

    def test_block_bootstrap_is_reproducible_and_bounded(self):
        rates = np.array([0.6, 0.8, 1.0, 0.4, 0.7, 0.9])
        first = block_bootstrap_ci(rates, block_size=2, n_boot=100, seed=7)
        second = block_bootstrap_ci(rates, block_size=2, n_boot=100, seed=7)
        self.assertEqual(first, second)
        self.assertLessEqual(first[0], first[1])
        self.assertGreaterEqual(first[0], 0.0)
        self.assertLessEqual(first[1], 1.0)


if __name__ == "__main__":
    unittest.main()
