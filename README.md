# BVMT Multimodal Quantitative Risk & Perception Engine
### Smart Investment Challenge — Bourse des Valeurs Mobilières de Tunis (BVMT)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg)](https://pytorch.org/)
[![NVIDIA DLI](https://img.shields.io/badge/NVIDIA%20DLI-Multimodal%20AI-76B900.svg)](https://www.nvidia.com/en-us/training/)
[![Status](https://img.shields.io/badge/Status-Production%20Ready-success.svg)]()

An institutional-grade multimodal quantitative risk engine designed for frontier equities on the **Bourse des Valeurs Mobilières de Tunis (BVMT)**. The system integrates deep computer vision (candlestick chart representations), tabular microstructure features, causal historical analog retrieval, and heterogeneous regulatory knowledge graphs to produce publication-grade research memorandums.

---

## 1. NVIDIA DLI Multimodal AI Curriculum Mapping

The project architecture strictly implements the 4 core pillars of the NVIDIA Deep Learning Institute (DLI) Multimodal AI framework:

```
+--------------------------------------------------------------------------------------------------+
|                                    MULTIMODAL RISK ENGINE                                       |
+------------------------------------+-------------------------------------------------------------+
| Part 1: Visual Perception          | - Frozen ResNet-18 Candlestick Encoder (128x128x3 Tensors)  |
|                                    | - YOLOv8 Multi-Pattern Bounding Box Annotations (Overlay)   |
+------------------------------------+-------------------------------------------------------------+
| Part 2: Causal Analog Retrieval    | - Joint 83-dim L2 Index (50% PCA-64 Visual + 50% Tabular)   |
|                                    | - Strict Causality (t - 20d) & 20-Day Same-Ticker Cooldown  |
+------------------------------------+-------------------------------------------------------------+
| Part 3: Knowledge Graph & Text RAG | - 399-Node NetworkX Graph: 362 Audited AFC Corporate Actions|
|                                    | - BFS Querying (Hops=2) + BAAI/bge-m3 CMF Regulatory RAG    |
+------------------------------------+-------------------------------------------------------------+
| Part 4: Generative VLM Synthesis   | - Gemini Multimodal VLM (gemini-4-hydrogen / 3.5-flash-lite)|
|                                    | - Deterministic Template Fallback & ReportLab PDF Generator |
+------------------------------------+-------------------------------------------------------------+
```

1. **Part 1 — Visual Perception & Pre-trained Encoders:**
   - Pre-rendered **128×128×3 minimalist chart tensors**:
     - **Ch0:** 60-day Candlestick OHLC bars + 20-day Simple Moving Average (SMA).
     - **Ch1:** Normalized log-volume bars + 20-day Close-to-Close volatility trajectory.
     - **Ch2:** 60-day relative strength trajectory vs. the TUNINDEX benchmark.
   - Spatial visual features extracted via a frozen **Candlestick ResNet-18** (`models/resnet18_candlestick_8class.pth`).
   - Localized pattern visual perception via **YOLOv8** (`models/yolov8n.pt`), strictly utilized as an interpretability overlay without contaminating quantitative predictions.

2. **Part 2 — Causal Multimodal Retrieval & Historical Analogs:**
   - Joint 83-dimensional embedding index combining normalized visual PCA features and standardized tabular microstructure features.
   - **Strict Causality Constraint:** Analog dates are strictly bounded by $t_{\text{analog}} \le t_{\text{query}} - 20 \text{ trading days}$.
   - **Same-Ticker Cooldown:** Deduplication algorithm enforces that no two historical analogs originate from the same ticker within 20 trading days (~28 calendar days).
   - Generates top-20 empirical pool metrics (`median_realized_vol`, `drawdown_count_gt_5pct`, `drawdown_rate`) and top-5 case studies.

3. **Part 3 — Heterogeneous Knowledge Graphs & Regulatory RAG:**
   - Directed multigraph (`src/graph_rag.py`) built from 362 audited corporate actions from AFC (`data/raw/corporate_actions_afc.csv`) covering 2010–2026.
   - Structured relations: `(Ticker, PAID_DIVIDEND, Value, Date)`, `(Ticker, BONUS_ISSUE, Ratio, Date)`, `(Ticker, NOMINAL_SPLIT, Ratio, Date)`, and `(Ticker, IN_SECTOR, Sector)`.
   - Governed by BVMT/CMF regulatory nodes (Article 20 ±3%/±6% reservation thresholds, BCT TMM risk-free benchmark, odd-lots rules).
   - Queried via Breadth-First Search (BFS, `hops=2`) with causal ex-date filtering.
   - Complemented by dense semantic retrieval over CMF regulatory articles via BAAI/bge-m3 dense embeddings.

4. **Part 4 — Generative VLM Synthesis & Institutional Reporting:**
   - Multimodal Visual-Language Model synthesis (`src/vlm_synthesizer.py`) integrating tabular risk metrics, analog precedents, corporate action graph history, and annotated chart PNGs.
   - Supports online Gemini inference (`gemini-4-hydrogen` / `gemini-3.5-flash-lite`) at low temperature (0.2).
   - Deterministic template fallback guarantees 100% reproducible execution offline.
   - Automatic generation of 2-page publication-grade PDF research memorandums (`reports/`) via ReportLab.

---

## 2. Quantitative Benchmark: LOCKED_TEST (2023–2026) Master Table

All models evaluated strictly on the out-of-fold holdout period (`2023-01-01` to `2026-11-20`, $N = 13,645$ observations across 15 audited liquid BVMT equities). Volatility targets $y_{\text{vol}} = \ln(\text{RV}_{20\text{d}})$ and drawdown targets $y_{\text{dd}} = \mathbf{1}_{\{\text{DD}_{20\text{d}} > 5\%\}}$.

| Model Paradigm | Vol $R^2$ | Vol RMSE | Vol $R^2$ (95% CI) | DD AUC | DD Brier | DD AUC (95% CI) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **HAR_C2C (Classical Anchor)** | 0.1930 | 0.3963 | [0.1552, 0.2366] | — | — | — |
| **Ridge (Stage 2 Champion)** | **0.2014** | **0.3942** | [0.1572, 0.2528] | — | — | — |
| **HistGradBoost (Stage 2 Tree)** | 0.1179 | 0.4144 | [0.0566, 0.1776] | **0.6565** | 0.1330 | [0.5966, 0.7172] |
| **Tabular_GRN / Anchor_Only (Stage 3/5)** | **0.2014** | **0.3942** | [0.1572, 0.2528] | 0.6190 | 0.1321 | [0.5718, 0.6662] |
| **Anchored_CrossAttn (Stage 5 ResNet-18)** | 0.1045 | 0.4175 | [0.0222, 0.1936] | 0.5739 | **0.1241** | [0.5336, 0.6172] |
| **Anchored_CrossAttn (Stage 5 CLIP ViT)** | 0.1256 | 0.4125 | [0.0652, 0.1921] | 0.5348 | 0.1242 | [0.4910, 0.5808] |
| **Anchored_Concat (Stage 5 ResNet-18)** | 0.1390 | 0.4094 | [0.0722, 0.2094] | 0.5745 | 0.1238 | [0.5305, 0.6237] |
| **FAISS Analog k-NN (Causal $k=20$)** | -0.4505 | 0.5313 | [-0.5566, -0.3799] | 0.4933 | 0.1689 | [0.4663, 0.5232] |

> **Ablation & Gating Note (Stage 4 RC-GMU on Validation Split):**  
> In Stage 4 validation ablations, the Regime-Conditioned Gated Multimodal Unit (`RC-GMU`) demonstrated dynamic modality shifting: tabular features dominate during tranquil markets ($w_{\text{tab}} > 0.85$), while visual chart tokens and volume expansion features receive increased gating weight during market stress and elevated volatility regimes. On the locked test set, the anchored architecture preserves strong calibration (`Brier = 0.1241`), effectively dampening false alarms during illiquidity shocks.

---

## 3. Repository & Folder Layout

The repository is organized cleanly with strict preservation of iterative research notebooks:

```
bvmt_chart_reader/
├── main.py                           # Unified CLI and Importable Production Entrypoint
├── requirements.txt                  # Production dependencies
├── README.md                         # Architecture overview & benchmark documentation
├── .gitignore                        # Strict exclusion of .env, *.npy, caches, large files
│
├── src/                              # Clean production pipeline modules
│   ├── data_loader.py                # OHLCV ingestion + 128x128x3 & presentation renderers
│   ├── risk_engine.py                # Anchored Cross-Attention multimodal risk engine
│   ├── analog_retriever.py           # Causal FAISS historical analog retrieval
│   ├── graph_rag.py                  # NetworkX Knowledge Graph for corporate actions & rules
│   ├── rag_engine.py                 # Dense CMF regulatory & news semantic search (FAISS/BGE)
│   ├── yolo_annotator.py             # YOLOv8 visual pattern bounding box overlay
│   ├── vlm_synthesizer.py            # Gemini VLM multimodal narrative synthesis
│   ├── report_generator.py           # ReportLab institutional 2-page PDF generator
│   ├── data_pipeline.py              # Backward corporate action adjustment engine
│   └── features_and_baselines.py     # 19 standardized tabular features & HAR baselines
│
├── notebooks/                        # Development & Kaggle GPU notebooks
│   ├── v6/                           # Authoritative Executed Kaggle Production Notebooks:
│   │   ├── 01_bvmt_data_audit_2010_2026.ipynb
│   │   ├── 02_labels_leakage_and_baselines.ipynb
│   │   ├── 03-unimodal-deep-encoders.ipynb
│   │   ├── 04-rc-gmu-ablation-and-holdout (1).ipynb
│   │   └── 05-anchored-cross-attention-and-final-eval (1).ipynb
│   ├── v1/ to v5/                    # Preserved historical iterative notebooks
│   └── non_executed/                 # Reference experimental stubs
│
├── results/                          # Checkpoints & evaluation artifacts
│   ├── nb03_out/                     # Stage 3 unimodal encoders output & summary
│   ├── nb04_out/                     # Stage 4 RC-GMU checkpoint (rc_gmu_final.pt) & plots
│   └── nb05_out/                     # Stage 5 Anchored checkpoint & locked_test_master_table.csv
│
├── models/                           # Neural network backbones
│   ├── resnet18_candlestick_8class.pth  # Pre-trained Candlestick ResNet-18 (42.7 MB)
│   ├── gmu_fusion_model.pth             # Multimodal GMU backbone (43.1 MB)
│   └── yolov8n.pt                       # YOLOv8 pattern detection model (6.2 MB)
│
├── data/                             # Data store
│   ├── processed/                    # Audited master parquets (bvmt, tunindex, ml_dataset)
│   ├── raw/                          # AFC corporate actions CSV (362 actions), HTML caches
│   └── regulatory_cmf/               # Textual corpus of CMF general regulations & market rules
│
├── archive/legacy_v1/                # Preserved original v1 code (12 legacy modules + drafts)
│   ├── README.md                     # Legacy-to-production migration guide
│   ├── src_modules/                  # Archived v1 modules (backtester, scraper, etc.)
│   └── draft_notebooks/              # Archived draft exploration notebooks
│
└── reports/                          # Generated institutional PDF research memorandums
```

---

## 4. Quickstart & Usage

### Installation
Clone the repository and install the production dependencies:

```bash
git clone -b Yassine https://github.com/hoss2004/PiDeepLearning_Finance.git
cd PiDeepLearning_Finance
pip install -r requirements.txt
```

### End-to-End CLI Analysis
Run an institutional risk analysis on any of the 20 liquid BVMT equities:

```bash
# Run analysis on BIAT and generate institutional PDF memorandum
python main.py --ticker BIAT --output reports/BIAT_Institutional_Report.pdf

# Run analysis on SFBT as of a specific historical date
python main.py --ticker SFBT --date 2026-11-20

# Output raw JSON metrics without generating a PDF
python main.py --ticker TJARI --json-only
```

### Python API Integration
Import and execute within custom workflows or quantitative trading systems:

```python
from main import run_full_analysis

# Run complete multimodal pipeline
report_data = run_full_analysis(
    ticker="BIAT",
    date="2026-11-20",
    output_pdf="reports/BIAT_report.pdf"
)

# Access structured quantitative outputs
print("Risk Tier:", report_data["risk_data"]["risk_tier"])
print("Annualized Volatility:", report_data["risk_data"]["annualized_vol_pct"], "%")
print("Calibrated Drawdown Prob:", report_data["risk_data"]["calibrated_drawdown_prob"])
print("Top Causal Analog:", report_data["analog_data"]["analogs"][0])
```

---

## 5. Academic Compliance & Governance

- **Zero Investment Advice:** In compliance with ethical financial research guidelines, this software strictly outputs objective risk forecasts (volatility, drawdown probability, market regime classification). It does **NOT** emit Buy, Hold, or Sell signals, trading recommendations, or target prices.
- **Strict Leakage Prevention:** All scalers, PCA components, anchors, and retrieval indices are fit strictly on the historical `TRAIN` split (`2010–2020`). Holdout validation (`2021–2022`) and locked test (`2023–2026`) data remain completely unseen during parameter optimization.
- **Audited Microstructure:** Corporate actions incorporate backward ex-date cash dividend and bonus share adjustments based on official CMF filings.
