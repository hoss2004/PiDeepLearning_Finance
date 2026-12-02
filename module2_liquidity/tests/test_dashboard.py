import unittest

import dashboard


class TestLocalDashboard(unittest.TestCase):
    def test_artifact_integrity_uses_expected_project_invariants(self):
        result = dashboard.validate_artifacts()

        self.assertTrue(result["ok"], result["checks"])
        self.assertEqual(result["counts"]["master_equities"], 75)
        self.assertEqual(result["counts"]["gate_pass_dates"], 3)
        self.assertTrue(any("Golden OCR" in warning for warning in result["warnings"]))

    def test_allowlist_excludes_golden_ocr_and_accepts_offline_checks(self):
        self.assertEqual(
            set(dashboard.CHECKS),
            {"panel", "evaluation", "analyst"},
        )
        self.assertTrue(dashboard.UI_FILE.is_file())
        with self.assertRaises(ValueError):
            dashboard.run_offline_check("golden")

    def test_dashboard_payload_contains_all_work_items_and_equities(self):
        payload = dashboard.dashboard_payload()

        self.assertEqual(len(payload["master"]), 75)
        self.assertEqual([item["id"] for item in payload["work"]], [f"T{i}" for i in range(10)])
        self.assertFalse(payload["security"]["secret_values_exposed"])


if __name__ == "__main__":
    unittest.main()
