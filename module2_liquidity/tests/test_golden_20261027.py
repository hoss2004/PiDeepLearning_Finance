"""T4 acceptance test: local OCR + repair_rows on 2026-10-27 vs GOLDEN ROWS."""
import unittest
from pathlib import Path
from PIL import Image

from local_ocr import extract_actions_bands_ocr, extract_p2_local, extract_p7_local, route_pdf_local
from repair_rows import repair_result
from self_heal import _assemble_p22, make_bands, render

GOLDEN = [
    {"mnemo": "DH", "isin": "TN0007670011", "trades": 39, "qty": 4338, "value_tnd": 82161, "close": 18.900, "change_pct": -1.00},
    {"mnemo": "LNDOR", "isin": "TN0007510019", "trades": 26, "qty": 1889, "value_tnd": 27599, "close": 14.550, "change_pct": 0.00},
    {"mnemo": "PGH", "isin": "TN0005700018", "trades": 91, "qty": 27357, "value_tnd": 692741, "close": 25.380, "change_pct": 0.36},
    {"mnemo": "SFBT", "isin": "TN0001100254", "trades": 77, "qty": 27559, "value_tnd": 372231, "close": 13.490, "change_pct": -0.07},
    {"mnemo": "AMV", "isin": None, "trades": 1, "qty": 10, "value_tnd": 126, "close": 12.560, "change_pct": -0.32},
    {"mnemo": "BHASS", "isin": None, "trades": 0, "qty": 0, "value_tnd": 0, "close": 75.980, "change_pct": 0.00},
]


class TestGolden20261027(unittest.TestCase):
    def test_golden_rows(self):
        date = "2026-10-27"
        route = route_pdf_local(date)
        p2 = extract_p2_local(render(date, route.market_indicators_page or 2))
        p7 = extract_p7_local(render(date, route.group_breakdown_page or 7))

        ordered, cache = [], {}
        for pno in route.actions_pages:
            pg = render(date, pno)
            pw = Image.open(pg).size[0]
            for bi, rows in enumerate(extract_actions_bands_ocr(make_bands(pg), pw)):
                ordered.append((pno, bi))
                cache[(pno, bi)] = rows

        p22, _ = _assemble_p22(cache, ordered)
        res = repair_result({"date": date, "report_type": "standard", "p2": p2, "p7": p7, "p22": p22})
        stocks = [r for r in res["p22"]["rows"] if r.get("row_type") == "stock"]
        by_isin = {r.get("isin"): r for r in stocks if r.get("isin")}
        by_mnemo = {r.get("mnemo"): r for r in stocks if r.get("mnemo")}

        for exp in GOLDEN:
            row = by_isin.get(exp["isin"]) if exp["isin"] else by_mnemo.get(exp["mnemo"])
            if row is None:
                row = by_mnemo.get(exp["mnemo"])
            self.assertIsNotNone(row, f"Missing golden row {exp['mnemo']}")
            self.assertEqual(row.get("trades"), exp["trades"], f"{exp['mnemo']} trades")
            self.assertEqual(row.get("qty"), exp["qty"], f"{exp['mnemo']} qty")
            self.assertAlmostEqual(float(row.get("value_tnd") or 0), exp["value_tnd"], delta=1.0, msg=f"{exp['mnemo']} value")
            self.assertAlmostEqual(float(row.get("close") or 0), exp["close"], places=2, msg=f"{exp['mnemo']} close")
            self.assertAlmostEqual(float(row.get("change_pct") or 0), exp["change_pct"], places=2, msg=f"{exp['mnemo']} var")


if __name__ == "__main__":
    unittest.main()
