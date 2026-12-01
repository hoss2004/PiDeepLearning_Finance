# BCT Macroeconomic Q&A & Reporting System

**Author:** Israa Omri (`Israa` branch) | **Corpus:** Annual Report of the Central Bank of Tunisia (*BCT 2025*, 253 pages)

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat) ![PyTorch](https://img.shields.io/badge/PyTorch-2.x%20NF4-EE4C2C?style=flat) ![RAG](https://img.shields.io/badge/RAG-BGE--M3%20%2B%20Qwen2.5--7B-1E3A8A?style=flat) ![Status](https://img.shields.io/badge/Status-Production%20Ready-2EA44F?style=flat)

An end-to-end Retrieval-Augmented Generation (RAG) and automated economic reporting engine built on the official **253-page Annual Report of the Central Bank of Tunisia (BCT 2025)**. Through a clean single-page web interface (`app/app.py`) or live Kaggle demo, users and analysts can **ask any question in natural language**—receiving verified answers with exact page citations and verbatim source proofs—and **generate and download a 3-page executive PDF report** summarizing Tunisia's macro-financial signals, Qwen-written plain-language chapters, and analytical charts linking central bank policy to the Tunisian stock market (BVMT).

---

## 1. Pipeline Architecture

The system follows a 4-stage pipeline validated through empirical benchmarks at both the document parsing stage (Stage 1) and the LLM reasoning stage (Stage 3):

```text
+-----------------------------------------------------------------------------+
|                    BCT MACROECONOMIC Q&A & REPORTING SYSTEM                 |
+-----------------------------------------------------------------------------+
| Stage 1: Document Extraction  | - Benchmarked PP-OCRv5, Qwen2-VL &          |
|          (253 Pages)          |   PaddleOCR-VL on RA_2025_fr.pdf            |
|                               | - Selected vl_full.json                     |
+-----------------------------------------------------------------------------+
| Stage 2: Chunking & Retrieval | - 835 Cards + OCR Letter-Spacing Repair     |
|                               | - BAAI/bge-m3 Dense Embeddings (1024-dim)   |
+-----------------------------------------------------------------------------+
| Stage 3: LLM Selection        | - Evaluated Qwen2.5-7B, LLaMA-3-8B, Mistral |
|          (4-bit NF4, Temp=0)  | - Selected Qwen2.5-7B (88.9%, 0 halluc.)    |
+-----------------------------------------------------------------------------+
| Stage 4: Summarization,       | - Qwen 6-Chapter Summary + 3 Macro Charts   |
|          PDF & Web Interface  | - Interactive Chatbox + 1-Click PDF App     |
+-----------------------------------------------------------------------------+
```

* **Stage 1 — Document Extraction:** Benchmarks 3 extraction engines across all 253 pages and selects **PaddleOCR-VL (`results/vl_full.json`)**, the only parser that preserves multi-column financial tables cleanly in HTML and isolates chart blocks accurately.
* **Stage 2 — Structured Chunking & Dense Indexing:** Converts `vl_full.json` into **835 structured cards** (`588` text paragraphs, `144` HTML tables, `103` isolated charts), repairs typographical letter-spacing OCR artifacts (e.g., `p e r f o r m a n c e` -> `performance`), excludes front-matter pages (`p <= 12`), and indexes all chunks using **`BAAI/bge-m3`**.
* **Stage 3 — Grounded Q&A & LLM Selection:** Evaluates 3 open-weight LLMs in 4-bit NF4 (`do_sample=False`). Each answer must provide `[page N]` citations and a verbatim proof checked by a 2-level grounding audit (`validate_factual_grounding`: 100% number verification + >= 85% proof overlap).
* **Stage 4 — Live Summarization, PDF Generation & Web App:** **Qwen2.5-7B** extracts key macroeconomic signals, writes **6 accessible investor-oriented economic summaries**, generates **3 Matplotlib causal charts**, and compiles **`gen_reports/qwen.pdf`**—all accessible via a clean single-page Chat & PDF Download web app (`app/app.py`).

---

## 2. Stage 1 Benchmark — Document Extraction (253 Pages)

Three extraction pipelines were executed on Kaggle Tesla T4 GPU across the full 253-page report (`RA_2025_fr.pdf`):

| Extraction Engine | Notebook | Output File | Runtime (T4) | Tables & Layout Quality | Chart Handling | Decision |
| :--- | :--- | :--- | :---: | :--- | :--- | :--- |
| **PP-OCRv5** | `ppocr.ipynb` | `ocr_RA_2025.json` | 113 min | ❌ Flat text lines (`0` HTML tables, headers/footers mixed) | ❌ Not supported | ❌ **Rejected** (breaks 2D table columns) |
| **Qwen2-VL-2B** | `qwen2vl.ipynb` | `qwen_full.json` | ~45 min | ❌ Free-text prompt output only (no HTML tables or layout tags) | ❌ Falsely reported `has_chart` on non-chart pages (e.g., Page 113 table) | ❌ **Rejected** (unreliable detection & unstructured output) |
| **PaddleOCR-VL** | `paddleocr_vl.ipynb` | `vl_full.json` | 130 min | ✅ **144 HTML `<table>` blocks** + clean filtering of `174` headers / `227` footers | ✅ **Accurately detects & reads 103 chart blocks** separately from tables | 🏆 **SELECTED (`vl_full.json`, 2.2 MB)** |

---

## 3. Stage 3 Benchmark — LLM Evaluation (18 Questions: 10 DEV + 8 FRESH)

All three open-weight LLMs were evaluated on the exact same `vl_full.json` + `BAAI/bge-m3` index (**4-bit NF4**, `do_sample=False`) across **10 development questions (`DEV`)** and **8 unseen held-out questions (`FRESH`)**, including 2 deliberate out-of-scope traps (*Bitcoin price* and *Airbus deliveries*, absent from the BCT report):

| Model Tested (4-bit NF4) | Notebook | DEV (10 Qs) | FRESH (8 Qs) | Overall Score | Runtime (Latency) | VRAM | Anti-Hallucination *(Bitcoin & Airbus)* | Generated PDF Quality | Decision |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- | :--- |
| **Qwen2.5-7B-Instruct** | `qwen.ipynb` | **9 / 10** | **7 / 8** | **16 / 18 (88.9%)** | **236 s (13.1 s/Q)** | 6.71 GB | ✅ **2 / 2 (Zero hallucination)** | ✅ Clean layout, well-structured French summaries | 🏆 **SELECTED** |
| **LLaMA-3-8B-Instruct** | `llama3.ipynb` | 8 / 10 | **8 / 8** | **16 / 18 (88.9%)** | 571 s (31.7 s/Q) *(2.4× slower)* | 6.85 GB | ❌ **1 / 2** *(Invented Bitcoin = 1.1B TND)* | ❌ Raw `**` tags leaked, unit errors, omits TUNINDEX | ❌ **Rejected** |
| **Mistral-7B-Instruct-v0.3** | `mistral.ipynb` | 7 / 10 | 5 / 8 | 12 / 18 (66.7%) | 382 s (21.2 s/Q) | **5.29 GB** | ❌ **0 / 2** *(Invented Bitcoin = 5.3B TND)* | ⚠️ Truncated sentence in Section 1 | ❌ **Rejected** |

![LLM Comparison Chart](figures/accuracy_comparison.png)

### Why Qwen2.5-7B-Instruct Was Chosen for Production
1. **Top Accuracy & 2.4× Faster Inference:** Matches the highest overall accuracy (**88.9%**) while running **2.4× faster** than LLaMA-3-8B (`236s` vs `571s`), making live interactive Q&A practical.
2. **Strict Zero Hallucination (`2/2`):** When asked about data absent from the BCT report (Bitcoin and Airbus), both Mistral (`5.3B dinars`) and LLaMA-3 (`1.1B dinars`) fabricated numbers from unrelated tables, whereas Qwen2.5-7B refused both cleanly.
3. **Superior Summarization & Formatting:** Produces clean, readable French chapters with zero Markdown artifacts or unit contradictions.

---

## 4. Investor Insights & Generated Executive PDF Report

Using the retrieved BCT passages, **Qwen2.5-7B** translates 253 pages of dense central-bank prose into a **3-page executive PDF (`gen_reports/qwen.pdf`)** tailored for retail investors, analysts, and savers. For each of the 6 economic themes, Qwen summarizes *(1) what officially happened `[page N]`* and *(2) what it concretely implies for household budgets, borrowing costs, and portfolio decisions*.

Beyond raw figures, the pipeline uncovers **three actionable macro-to-market relationships** saved in `figures/`:

1. **Monetary Easing ➔ Stock Market Rally (`figures/fig1_transmission_bourse.png`):**  
   Tracks how the BCT's policy rate cut (`8.00%` -> `7.00%`, `-100 bps`) lowers money-market rates (`TMM`) and bank deposit yields, prompting capital reallocation toward dividend-paying equities on the BVMT and supporting the **`+35.12%` TUNINDEX surge**. *Helps equity investors anticipate sector rotation during rate-cut cycles.*
2. **Disinflation & Positive Real Returns (`figures/fig3_inflation_taux_reel.png`):**  
   Shows inflation decelerating to `4.90%` against a `7.00%` policy rate, restoring a positive **real interest rate (`+2.10%`)** via the Fisher relation ($r = i - \pi$). *Helps savers and bondholders verify that local currency savings preserve real purchasing power.*
3. **External Shield & Dinar Stability (`figures/fig2_bouclier_devises.png`):**  
   Quantifies how **tourism receipts + diaspora remittances (TRE)** absorb Tunisia's merchandise trade deficit and preserve FX reserves at **`106 days` of imports** (above the critical 90-day alert threshold). *Helps investors assess currency risk and imported-inflation pressure.*

---

## 5. Notebooks & Repository Layout

### Notebooks in Pipeline Order

| Notebook | Location | Role |
| :--- | :--- | :--- |
| `ppocr.ipynb` | `notebooks/ocr/` | PP-OCRv5 full 253-page extraction (`ocr_RA_2025.json`) |
| `paddleocr_vl.ipynb` | `notebooks/ocr/` | PaddleOCR-VL full 253-page parser -> `vl_full.json` *(Selected)* |
| `qwen2vl.ipynb` | `notebooks/ocr/` | Qwen2-VL-2B chart extraction attempt (`qwen_full.json`) |
| `qwen.ipynb` | `notebooks/llm&rag/` | **Main Production Pipeline (Qwen2.5-7B RAG + 18-Q Benchmark + PDF + Live Cell)** |
| `mistral.ipynb` | `notebooks/llm&rag/` | Mistral-7B-Instruct-v0.3 benchmark & PDF generation |
| `llama3.ipynb` | `notebooks/llm&rag/` | LLaMA-3-8B-Instruct benchmark & PDF generation |
| `llm_comparaison.ipynb` | `notebooks/` | Final 3-LLM comparison; outputs chart saved in `figures/accuracy_comparison.png` |

### Folder Structure

```text
├── README.md                              # Project documentation & empirical benchmarks
├── requirements.txt                       # Full GPU/Kaggle pipeline dependencies
├── .gitignore                             # Exclusions for caches & temporary files
│
├── app/
│   ├── app.py                             # Single-page Chatbox + 1-Click PDF Download UI
│   └── requirements.txt                   # Lightweight CPU dependencies for the web interface
│
├── notebooks/
│   ├── llm_comparaison.ipynb              # Final 3-LLM comparative benchmark
│   ├── ocr/                               # ppocr.ipynb, paddleocr_vl.ipynb, qwen2vl.ipynb
│   └── llm&rag/                           # qwen.ipynb, mistral.ipynb, llama3.ipynb
│
├── results/
│   ├── vl_full.json                       # Selected PaddleOCR-VL output (2.2 MB)
│   ├── ocr_RA_2025.json                   # PP-OCRv5 full extraction output (2.4 MB)
│   ├── qwen_full.json                     # Qwen2-VL full extraction output (150 KB)
│   ├── qwen_eval_results.json             # Quantitative metrics — Qwen2.5-7B-Instruct
│   ├── mistral_eval_results.json          # Quantitative metrics — Mistral-7B-Instruct-v0.3
│   └── llama3_eval_results.json           # Quantitative metrics — LLaMA-3-8B-Instruct
│
├── figures/                               # Macro & benchmark visualizations (PNG)
│   ├── fig1_transmission_bourse.png
│   ├── fig2_bouclier_devises.png
│   ├── fig3_inflation_taux_reel.png
│   └── accuracy_comparison.png
│
└── gen_reports/                           # Compiled Executive PDF reports
    ├── qwen.pdf                           # Selected Qwen2.5-7B official synthesis report
    ├── rapport_macro_mistral_2025.pdf     # Mistral-7B generated report
    └── rapport_macro_llama3_2025.pdf      # LLaMA-3-8B generated report
```

---

## 6. Quickstart & Testing Options

### Option 1 — Run the Local Web Interface (`app/app.py`)
Ideal for testing directly on any standard laptop (CPU only, no GPU or manual upload required):
```bash
git clone -b Israa https://github.com/hoss2004/PiDeepLearning_Finance.git
cd PiDeepLearning_Finance
pip install -r app/requirements.txt
streamlit run app/app.py
```
* Automatically loads `results/vl_full.json` silently in the background.
* Provides clickable pre-tested Qwen2.5-7B benchmark examples + live BM25 extractive retrieval for any custom BCT question, plus **1-click automatic PDF generation and download**.

### Option 2 — Test Live `Qwen2.5-7B` Directly Inside Kaggle Notebook (GPU T4)
Open `notebooks/llm&rag/qwen.ipynb` on Kaggle (Accelerator: **GPU T4**) with `results/vl_full.json` attached, run the notebook, and execute the interactive `show(question)` cell at the end to ask live questions directly to Qwen2.5-7B-Instruct.

### Option 3 — Live Neural Inference via API / Cloud Backend (Optional)
For full live LLM inference powering a separate client UI, the pipeline can also be served via **Kaggle T4 FastAPI + Cloudflare Tunnel** or **Hugging Face Inference API / local Ollama (`qwen2.5:7b`)**.

---

## 7. Compliance & Guardrails

* **Zero Investment Advice:** Strictly descriptive macroeconomic analysis—any buy/sell/allocation query (`ADVICE_RE`) is automatically blocked with *"Je ne donne pas de conseil d'investissement."*
* **Zero Hallucination & Source Traceability:** Every answer is grounded in retrieved BCT passages (`[page N]`) and verified for numerical consistency; absent out-of-scope queries return *"Information absente des passages."*
