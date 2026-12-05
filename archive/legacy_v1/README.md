# Archive: Legacy v1 Modules & Draft Notebooks

These files represent the original v1 iterative development of the BVMT Chart Reader project,
preserved for academic auditability and professor review.

**DO NOT DELETE THIS DIRECTORY.**

## Contents Overview

| Subdirectory | Description |
|---|---|
| `src_modules/` | Original v1 helper scripts, legacy scrapers, CNN prototypes, and meta-classifiers |
| `draft_notebooks/` | Earlier Colab draft notebooks from iterative experiments (v1–v4) |

## Complete Legacy to Production Architecture Mapping

| Legacy v1 File | Status | Modern Production Replacement (v6) |
|---|---|---|
| `pipeline.py` | Archived | `main.py` (Unified CLI & Importable API) |
| `data_loader.py` (v1) | Replaced | `src/data_loader.py` (Dual 128x128x3 + Presentation Candlestick Renderer) |
| `chart_renderer.py` | Archived | `src/data_loader.py` (Canonical 128x128x3 + Matplotlib Renderer) |
| `vision_model.py` | Archived | Frozen ResNet-18 (`models/resnet18_candlestick_8class.pth`) in `src/risk_engine.py` |
| `pattern_engine.py` | Archived | `src/yolo_annotator.py` (Visual Overlay Annotator only) |
| `volume_scorer.py` | Archived | `src/features_and_baselines.py` + `src/risk_engine.py` |
| `fusion_model.py` | Archived | `results/nb05_out/anchored_cross_attn_final.pt` |
| `meta_classifier.py` | Archived | Ephemeral Ridge + HistGradientBoosting Anchors in `src/risk_engine.py` |
| `backtester.py` | Archived | Rigorous Out-of-Fold Evaluation in `results/nb05_out/locked_test_master_table.csv` |
| `scraper_bvmt.py` | Archived | EOD Sikafinance API with offline parquet fallback in `src/data_loader.py` |
| `scraper_news.py` | Archived | Pre-indexed CMF & IlBoursa corpus in `src/rag_engine.py` |
| `llm_synthesizer.py` | Archived | `src/vlm_synthesizer.py` (Gemini VLM + Deterministic Template Fallback) |
