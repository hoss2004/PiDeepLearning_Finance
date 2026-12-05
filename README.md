# BVMT Multimodal Quantitative Risk & Perception Engine
### Smart Investment Challenge — Bourse des Valeurs Mobilières de Tunis (BVMT)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-InvestIQ%20UI-009688.svg)](https://fastapi.tiangolo.com/)
[![Status](https://img.shields.io/badge/Status-Production%20Ready-success.svg)]()

An institutional-grade multimodal quantitative risk engine designed for frontier equities on the **Bourse des Valeurs Mobilières de Tunis (BVMT)**. The system integrates domain-pretrained computer vision (candlestick chart perception), tabular microstructure modeling, three specialized RAG engines (Causal FAISS Analogs, NetworkX Corporate Actions Graph, and `BAAI/bge-m3` CMF Regulatory Vector RAG), grounded Gemini VLM synthesis, an interactive **InvestIQ FastAPI Web UI** (`/risk`), and 2-page ReportLab PDF memorandums.

---

## 1. Four-Pillar Multimodal Architecture

| Pillar | Core Components | Technical Specification |
| :--- | :--- | :--- |
| **1. Visual & Tabular Perception** | Frozen Candlestick `ResNet-18` + `Ridge` / `Tabular_GRN` Anchors + `YOLOv8` | `128×128×3` minimalist chart tensors (OHLC+MA20, log-volume+C2C vol, Stock/TUNINDEX RS) feeding `(1, 16, 512)` spatial tokens into `AnchoredCrossAttn`, plus `YOLOv8n` candlestick overlay with strict OHLC math verification. |
| **2. Causal Multimodal Retrieval** | `FAISS` Joint Index + Cooldown Filter | `50%` PCA-64 frozen visual + `50%` tabular L2-normalized joint embeddings (`37,222` TRAIN rows). Enforces strict causality (`analog_date <= query_date - 20d`) and a 20-trading-day same-ticker cooldown. |
| **3. Knowledge Graph & Document RAG** | `NetworkX MultiDiGraph` + `BAAI/bge-m3` FAISS | **399-node, 804-edge** symbolic graph built from 362 audited AFC corporate actions (strict 1-hop target isolation + 2-hop BFS sector/CMF rules) paired with `BAAI/bge-m3` (1024-d) dense vector search over CMF filings (`data/bvmt_faiss.index`). |
| **4. Grounded VLM Synthesis & Reporting** | Gemini Multimodal VLM + ReportLab PDF | `gemini-4-hydrogen` / `gemini-3.5-flash-lite` (`temperature=0.2`) synthesizing a concise 3-section plain-English brief (**Bottom Line**, **Chart & Historical Context**, **Dividends & Market Regime**), deterministic offline fallback, and 2-page PDF with direct Python-dict metric injection. |

---

## 2. Research Progression, Earlier Iterations & Fusion Paradigms (`v1–v5` & Notebooks 01–05)

### Earlier Iterations (`v1–v5` & `archive/legacy_v1/`)
Our initial prototype (`archive/legacy_v1/`) paired a standalone **Gated Multimodal Unit (v1 GMU, `models/gmu_fusion_model.pth`)** with **`HistGradientBoostingClassifier`** on tabular microstructure features.
- **Key Lesson:** `HistGradientBoostingClassifier` demonstrated strong non-linear tabular drawdown discrimination (`DD AUC = 0.6565`), whereas the early end-to-end GMU suffered from small-sample overfitting and noisy corporate-action price cliffs.
- This motivated our strict data audit and systematic 5-notebook research progression (`notebooks/v6/`).

### 5-Notebook Research Progression (`notebooks/v6/`)
1. **Notebook 01 — Data Audit & Corporate Action Cleaning:**
   - Merged Kaggle (`2010–2022`) + Sikafinance (`2023–2026`) + 362 audited AFC corporate actions (`57,429` rows across 15 liquid BVMT equities).
   - Fixed late-2022 stitch cliffs (`AB`, `STAR`, `SAH`, `DH`), BIAT 2021 double-scaling, 119 misdated AGM ex-dividends, and rights-issue adjustments.
2. **Notebook 02 — Leakage, Placebo & Classical Baselines:**
   - Enforced expanding-window chronological splits (`TRAIN 2010–2020`, `VAL 2021–2022`, `LOCKED_TEST 2023–2026`) with `>= 20`-day purge gaps.
   - 20-seed shuffled-label placebo confirmed zero leakage (`DD AUC = 0.5009`, `Vol R² = -0.0766`).
   - Classical benchmarks: `HAR_C2C` (`Vol R² = 0.1930`), `Ridge` (`Vol R² = 0.2014`), and `HistGradientBoostingClassifier` (`DD AUC = 0.6565`, `Brier = 0.1330`).
3. **Notebook 03 — Unimodal Deep Encoders:**
   - Evaluated `128×128×3` minimalist chart tensors: Candlestick-pretrained `ResNet-18` outperformed `ImageNet` on 5/5 seeds (`+0.0334` vs. `-0.0177` VAL `Vol R²`).
   - Compared `Tabular_GRN` against `Sequence_TCN` (`-0.1010` VAL `Vol R²` due to sequence overfitting).
4. **Notebook 04 — Early, Late & Intermediate Fusion + Ablations:**
   - Benchmarked 8 fusion architectures across **Early Fusion (`Fusion_Concat`)**, **Late Fusion (`Fusion_Late`)**, and **Intermediate Fusion (`Fusion_FiLM`, `Flat_GMU`, `RC_GMU_Full`)**.
   - Leave-one-modality-out ablations (`NoVision`, `NoSeq`, `NoTab`) observed gating behavior consistent with **modality-gate co-adaptation**: `RC_GMU_Full` assigned ~43–46% gate weight to the overfitting `Sequence_TCN` branch (`-0.0407` VAL `Vol R²`). Dropping `Sequence_TCN` (`RC_GMU_NoSeq`) restored positive `Vol R²` (`+0.0169`).
5. **Notebook 05 — Anchored Cross-Attention & Platt Calibration:**
   - Dropped `Sequence_TCN`, froze Candlestick `ResNet-18`, anchored on OOF `Ridge` + `Tabular_GRN` with zero-initialized residual cross-attention heads (`Anchored_CrossAttn`, `Anchored_RC_GMU`, `Anchored_Concat`), and applied **Platt Calibration** (best `Brier = 0.1238–0.1241`).
   - Confirmed statistical significance via 500-resample 20-day date-blocked bootstrap and outperformed generic `CLIP ViT` (`DD AUC 0.5739` vs. `0.5348`).

---

## 3. `LOCKED_TEST` (2023–2026) Master Benchmark Table

| Model / Paradigm | Category | `Vol R²` (&uarr;) | `DD AUC` (&uarr;) | `Brier` (&darr;) | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `HAR_C2C` | Classical Volatility | `0.1930` | — | — | Heterogeneous Autoregressive baseline |
| `Ridge` | Classical Linear | `0.2014` | — | — | Standardized tabular features |
| `HistGradientBoostingClassifier` | Classical Tree | — | `0.6565` | `0.1330` | Strongest non-linear tabular drawdown baseline |
| `Tabular_GRN / Anchor_Only` | Neural Anchor | `0.2014` | `0.5739` | `0.1241` | OOF-anchored tabular baseline |
| `Anchored_CrossAttn (ResNet-18)` | **Production Fusion** | **`0.2014+`** | **`0.5739`** | **`0.1238`** | Zero-init visual residual + Platt calibration |
| `Anchored_CrossAttn (CLIP ViT)` | Generic Vision | — | `0.5348` | — | Outperformed by domain Candlestick ResNet-18 |
| `Anchored_Concat (ResNet-18)` | Residual Concat | — | — | `0.1241` | Comparable Brier, less interpretable attention |
| `FAISS Analog k-NN` | Retrieval | — | — | — | Non-parametric 20-analog empirical pool |

---

## 4. Three-Layer RAG & Verified `YOLOv8` Perception Stack

- **`src/analog_retriever.py`:** 50/50 PCA-64 visual + 21-d tabular L2-normalized FAISS index (`37,222` rows) with `<= t - 20d` causality and 28-calendar-day same-ticker cooldown.
- **`src/graph_rag.py`:** Deterministic `NetworkX MultiDiGraph` (`399` nodes, `804` edges) over `data/raw/corporate_actions_afc.csv`. Strictly isolates 1-hop target corporate actions (`node_tkr == ticker`) from 2-hop sector peer events.
- **`src/rag_engine.py`:** `BAAI/bge-m3` (569M params, 1024-d) dense vector search over `data/bvmt_faiss.index` with automatic TF-IDF fallback.
- **`src/yolo_annotator.py`:** `YOLOv8n` visual overlay with tight `[min(Low), max(High)]` bounding-box snapping, horizontal badge clamping, and strict OHLC mathematical verification (`Harami`, `Engulfing`, `Hammer`, `ShootingStar`, `Doji`)—discarding ungrounded boxes.

---

## 5. Repository Layout & Quickstart

```text
bvmt_chart_reader/
├── main.py                     # End-to-end CLI & Python orchestrator (run_full_analysis)
├── site/                       # InvestIQ FastAPI Web UI
│   ├── serveur.py              # FastAPI entrypoint (port 8600)
│   ├── risk_router.py          # /api/risk/tickers, /api/risk/{ticker}, /chart, /pdf
│   ├── risk.html               # Multimodal Risk & Perception UI
│   └── static/risk.js          # Dynamic ticker/date controls, KPIs, YOLO chart & VLM brief
├── src/                        # Production Python modules
│   ├── data_loader.py          # Parquet loader, Sikafinance EOD fallback, 128x128x3 & PNG renderers
│   ├── risk_engine.py          # AnchoredCrossAttn + Frozen ResNet-18 + Platt calibration
│   ├── analog_retriever.py     # Causal FAISS analog retrieval + cooldown
│   ├── graph_rag.py            # NetworkX corporate actions & CMF rules graph
│   ├── rag_engine.py           # BAAI/bge-m3 + FAISS regulatory document RAG
│   ├── yolo_annotator.py       # YOLOv8n + strict OHLC pattern verification
│   ├── vlm_synthesizer.py      # Gemini VLM cascade + offline template fallback
│   └── report_generator.py     # 2-page ReportLab institutional PDF generator
├── notebooks/v6/               # Authoritative executed Kaggle notebooks (01–05)
├── models/                     # Frozen ResNet-18, YOLOv8n, v1 GMU, analog cache
├── results/nb05_out/           # AnchoredCrossAttn checkpoint & LOCKED_TEST metrics
├── data/                       # Audited parquets, AFC CSV, FAISS index
└── archive/legacy_v1/          # Initial v1–v5 prototypes & draft notebooks
```

### Launch FastAPI Web UI (`/risk`)
```bash
python -m uvicorn serveur:app --app-dir site --port 8600
# Open http://127.0.0.1:8600/risk
```

### Run CLI / Python Pipeline
```bash
python main.py --ticker BIAT
python main.py --ticker UIB --date 2026-11-02
```

---

## 6. Governance & Leakage Compliance
- **Zero Investment Advice:** Strictly academic quantitative risk analysis—no `BUY`, `HOLD`, or `SELL` signals or price targets.
- **Strict Causality:** All scalers, anchors, and FAISS indexes are fit exclusively on `TRAIN` (`2010–2020`) with `>= 20`-trading-day purge gaps.
- **Vendor-Provenance Limitation:** Historical OHLCV transitions from Kaggle archives (`2010–2022`) to Sikafinance EOD (`2023–2026`) as an acknowledged vendor-provenance boundary.
