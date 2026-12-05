# Module 2: Liquidity and Trading Risk (InvestIQ)
Pipeline: BVMT daily PDFs (image-only) -> local OCR -> repair with consistency rules ->
closed-set canonicalization to 75 master equities -> panel -> forecasting and evaluation.
- Data: download with fetch_physionomie.py (PDFs are about 1 GB, not in the repo)
- Master list: data_samples/master_stocks.csv ; date labels: data_samples/date_status.csv
- Tests: tests/test_golden_20261027.py (human-verified rows)
Status: extraction repair in progress, see BLOCKERS.md
