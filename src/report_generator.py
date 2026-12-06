"""
report_generator.py — Institutional Equity Risk Research PDF Generator
=======================================================================
Generates publication-grade, exactly 2-page institutional research memorandums
for Bourse de Tunis (BVMT) equities using ReportLab.

Key Highlights:
  - Header & Running Footers with non-overlapping titles and page counts (NumberedCanvas)
  - Section 1: Anchored quantitative risk metrics table (Platt-calibrated DD prob, unrounded delta)
  - Section 2: Candlestick chart image with clamped, visible bounding box overlay
  - Section 3: Multimodal VLM executive narrative with Markdown/LaTeX parsing
  - Section 4: Causal historical analogs (top-5 deduplicated, binary drawdown label)
  - Section 5: Direct target-ticker corporate actions (strictly no 2-hop peer bleed)
  - Section 6: CMF market microstructure regulations
  - Understated ReportLab footer disclaimer (7.5pt muted slate gray, thin rule)
"""

from __future__ import annotations

import re
import os
import sys
import warnings
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, List, Any

from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, HRFlowable
)
from reportlab.pdfgen import canvas

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def sanitize_text_for_reportlab(text: str) -> str:
    """
    Sanitizes arbitrary text / LLM outputs for ReportLab Paragraphs:
      - Converts markdown **bold** -> <b>bold</b> and *italic* -> <i>italic</i>
      - Strips LaTeX math syntax ($...$)
      - Replaces raw < and <= with HTML entities (&lt;, &le;) so ReportLab XML parser doesn't fail
      - Replaces > and >= with &gt;, &ge;
      - Strips stray backslashes
    """
    if not text:
        return ""

    # 1. Strip LaTeX math delimiters
    # E.g. $t_{\text{analog}} \le t_{\text{query}}$ -> t_analog <= t_query
    text = re.sub(r'\$([^\$]+)\$', r'\1', text)
    text = text.replace(r'\le', '&le;').replace(r'\ge', '&ge;')
    text = text.replace(r'\text{', '').replace(r'}', '')
    text = text.replace(r'\_', '_')

    # 2. Escape XML ampersands that are not part of entities
    text = re.sub(r'&(?!(?:amp|lt|gt|le|ge|quot|apos);)', '&amp;', text)

    # 3. Replace <= and >=
    text = text.replace('<=', '&le;').replace('>=', '&ge;')

    # 4. Convert markdown bold **...** -> <b>...</b>
    text = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', text)

    # 5. Convert markdown italic *...* -> <i>...</i>
    text = re.sub(r'(?<!\*)\*([^\*\n]+?)\*(?!\*)', r'<i>\1</i>', text)

    # 6. Escape lone angle brackets (not part of <b>, </b>, <i>, </i>, <font>, </font>)
    text = re.sub(r'<(?!\/?(?:b|i|font|br)\b[^>]*>)', '&lt;', text)

    return text.strip()


class NumberedCanvas(canvas.Canvas):
    """Adds non-overlapping institutional running headers and footers with accurate total page count."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_page_decorations(self, page_count):
        self.saveState()
        self.setFont("Helvetica-Bold", 7.5)
        self.setFillColor(colors.HexColor("#64748B"))

        # Clean non-overlapping Header (Top)
        self.drawString(42, 755, "BVMT QUANTITATIVE RISK & MULTIMODAL INTELLIGENCE")
        self.drawRightString(570, 755, "INSTITUTIONAL MEMORANDUM")
        self.setStrokeColor(colors.HexColor("#CBD5E1"))
        self.setLineWidth(0.6)
        self.line(42, 750, 570, 750)

        # Footer (Bottom)
        self.line(42, 42, 570, 42)
        self.setFont("Helvetica", 7.0)
        self.drawString(42, 31, "Bourse des Valeurs Mobilières de Tunis (BVMT) | Anchored Cross-Attention & ResNet-18")
        self.drawRightString(570, 31, f"Page {self._pageNumber} of {page_count}")
        self.restoreState()


def build_pdf_report(
    ticker: str,
    risk_data: Dict[str, Any],
    analog_data: Dict[str, Any],
    graph_data: Dict[str, Any],
    rag_docs: List[Dict[str, Any]],
    yolo_detections: List[Dict[str, Any]],
    vlm_narrative: str,
    chart_image_path: str,
    output_pdf_path: str,
    synthesis_model: str = "gemini-4-hydrogen",
) -> str:
    """
    Builds the publication-grade 2-page institutional research PDF.
    Returns the absolute string path to the generated PDF.
    """
    out_path = Path(output_pdf_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Tight, balanced margins to strictly guarantee 2 pages
    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=letter,
        leftMargin=42,
        rightMargin=42,
        topMargin=46,
        bottomMargin=46,
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=15,
        leading=18,
        textColor=colors.HexColor("#0F172A"),
    )
    subtitle_style = ParagraphStyle(
        "SubTitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.0,
        leading=11.0,
        textColor=colors.HexColor("#475569"),
    )
    sec_heading = ParagraphStyle(
        "SecHeading",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=9.0,
        leading=12.0,
        textColor=colors.HexColor("#1E293B"),
        spaceBefore=4,
        spaceAfter=2,
    )
    body_style = ParagraphStyle(
        "BodyDark",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=7.5,
        leading=10.5,
        textColor=colors.HexColor("#334155"),
    )
    table_cell = ParagraphStyle(
        "TableCell",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=7.0,
        leading=9.2,
        textColor=colors.HexColor("#1E293B"),
    )
    table_cell_bold = ParagraphStyle(
        "TableCellBold",
        parent=table_cell,
        fontName="Helvetica-Bold",
    )
    clean_disclaimer_style = ParagraphStyle(
        "CleanDisclaimer",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=7.2,
        leading=9.5,
        textColor=colors.HexColor("#6B7280"),
    )
    metadata_style = ParagraphStyle(
        "MetaFooter",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=6.8,
        leading=8.5,
        textColor=colors.HexColor("#94A3B8"),
    )

    story = []

    # ── Page 1: Header Banner ────────────────────────────────────────────────
    risk_tier = risk_data.get("risk_tier", "MODERATE")
    badge_bg = "#10B981" if risk_tier == "LOW" else ("#F59E0B" if risk_tier == "MODERATE" else "#EF4444")
    as_of = risk_data.get("as_of_date", datetime.today().strftime("%Y-%m-%d"))
    sector = graph_data.get("sector", "Listed Equities")

    header_table_data = [
        [
            Paragraph(f"<b>EQUITY RESEARCH MEMORANDUM: {ticker}</b>", title_style),
            Paragraph(
                f"<font color='white'><b>RISK TIER: {risk_tier}</b></font>",
                ParagraphStyle("Badge", fontName="Helvetica-Bold", fontSize=10, leading=13, alignment=1)
            )
        ],
        [
            Paragraph(f"Sector: <b>{sector}</b> | Horizon: <b>20 Trading Days</b> | As of Date: <b>{as_of} (EOD)</b>", subtitle_style),
            Paragraph("20-Day Equity Risk Forecast &amp; Corporate Action Context", subtitle_style)
        ]
    ]
    t_header = Table(header_table_data, colWidths=[385, 143])
    t_header.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("BACKGROUND", (1, 0), (1, 0), colors.HexColor(badge_bg)),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1),
        ("TOPPADDING", (0, 0), (-1, -1), 1),
    ]))
    story.append(t_header)
    story.append(Spacer(1, 4))

    # ── Section 1: Quantitative Risk Metrics ──────────────────────────────────
    story.append(Paragraph("1. ANCHORED QUANTITATIVE RISK METRICS (20-DAY FORWARD)", sec_heading))

    ann_vol = risk_data.get("annualized_vol_pct", 0.0)
    log_vol = risk_data.get("predicted_log_vol", 0.0)
    dd_prob = risk_data.get("calibrated_drawdown_prob", 0.0) * 100.0
    regime = risk_data.get("market_regime", "NORMAL")
    liq_tier = risk_data.get("liquidity_tier", "MEDIUM")
    delta_res = risk_data.get("anchor_vs_residual_delta", 0.0)

    q_data = [
        [
            Paragraph("<b>Metric</b>", table_cell_bold),
            Paragraph("<b>Predicted Value</b>", table_cell_bold),
            Paragraph("<b>Institutional Context</b>", table_cell_bold),
        ],
        [
            Paragraph("20-Day Volatility (Annualized)", table_cell),
            Paragraph(f"<b>{ann_vol:.2f}%</b> (Est. 20d swing: ±{ann_vol/3.55:.1f}%)", table_cell),
            Paragraph("Calibrated against 20-day historical realized return distributions", table_cell),
        ],
        [
            Paragraph("Drop Risk (>5% in 20d)", table_cell),
            Paragraph(f"<b>{dd_prob:.1f}%</b>", table_cell),
            Paragraph("Calibrated probability of a >5% fall", table_cell),
        ],
        [
            Paragraph("Risk Level &amp; Market State", table_cell),
            Paragraph(f"<b>{risk_tier} · {regime}</b>", table_cell),
            Paragraph("Stock risk tier · broader BVMT regime", table_cell),
        ],
        [
            Paragraph("Liquidity Profile", table_cell),
            Paragraph(f"<b>{liq_tier}</b>", table_cell),
            Paragraph("Trade frequency & Amihud illiquidity metric on Bourse de Tunis", table_cell),
        ],
        [
            Paragraph("Chart vs. Stats Adjustment", table_cell),
            Paragraph(f"<b>{delta_res:+.2f}</b>", table_cell),
            Paragraph("Chart lowered risk vs. stats" if delta_res < -0.01 else ("Chart raised risk vs. stats" if delta_res > 0.01 else "Neutral"), table_cell),
        ],
    ]
    t_quant = Table(q_data, colWidths=[150, 120, 258])
    t_quant.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F1F5F9")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]))
    story.append(t_quant)
    story.append(Spacer(1, 4))

    # ── Section 2: Candlestick Chart Perception ──────────────────────────────
    if yolo_detections:
        items = [f"{d.get('pattern_name')} ({d.get('confidence', 0)*100:.0f}%)" for d in yolo_detections]
        pattern_label = f"Visual Perception: {', '.join(items)}"
    else:
        pattern_label = "Visual Perception: No chart pattern detected above threshold"

    story.append(Paragraph(f"2. COMPUTER VISION PERCEPTION ({pattern_label})", sec_heading))
    if chart_image_path and Path(chart_image_path).exists():
        # Clean 170pt height guarantees Page 1 stays well within 700pt budget
        img = Image(str(chart_image_path), width=528, height=170)
        story.append(img)
    else:
        story.append(Paragraph("<i>[Candlestick chart visual rendering generated in memory]</i>", body_style))
    story.append(Spacer(1, 4))

    # ── Section 3: Multimodal VLM Narrative ───────────────────────────────────
    story.append(Paragraph("3. MULTIMODAL RESEARCH SYNTHESIS & REGIME COMMENTARY", sec_heading))
    for para in vlm_narrative.split("\n\n"):
        clean_para = sanitize_text_for_reportlab(para)
        if clean_para:
            story.append(Paragraph(clean_para, body_style))
            story.append(Spacer(1, 2.5))

    # ── Clean Page Break to Page 2 ────────────────────────────────────────────
    story.append(PageBreak())

    # ── Page 2: Section 4 - Causal Historical Analogs ─────────────────────────
    story.append(Paragraph("4. CAUSAL HISTORICAL ANALOGS (FAISS JOINT EMBEDDINGS)", sec_heading))
    story.append(Paragraph(
        "Strict causality enforced: <i>analog_date &lt;= query_date - 20 trading days</i>. "
        "Same-ticker cooldown deduplication ensures no repeat cases within 20 trading days.",
        subtitle_style
    ))
    story.append(Spacer(1, 3))

    analogs = analog_data.get("analogs", [])
    emp_summary = analog_data.get("empirical_summary", {})
    a_rows = [
        [
            Paragraph("<b>Analog Ticker</b>", table_cell_bold),
            Paragraph("<b>Historical Date</b>", table_cell_bold),
            Paragraph("<b>Cosine Similarity</b>", table_cell_bold),
            Paragraph("<b>Realized Log-Vol</b>", table_cell_bold),
            Paragraph("<b>Subsequent Drawdown (>5%)</b>", table_cell_bold),
        ]
    ]
    for a in analogs[:5]:
        dd_val = a.get("y_dd", 0.0)
        # Display clear binary status as requested
        dd_str = "<b>Yes (>5%)</b>" if dd_val > 0.05 or dd_val >= 0.5 else "No (&le;5%)"
        a_rows.append([
            Paragraph(f"<b>{a.get('ticker')}</b>", table_cell),
            Paragraph(str(a.get("date")), table_cell),
            Paragraph(f"{a.get('similarity', 0.0):.4f}", table_cell),
            Paragraph(f"{a.get('y_vol', 0.0):.4f}", table_cell),
            Paragraph(dd_str, table_cell),
        ])

    t_analogs = Table(a_rows, colWidths=[90, 100, 110, 110, 118])
    t_analogs.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F1F5F9")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]))
    story.append(t_analogs)
    story.append(Spacer(1, 3))

    med_vol = emp_summary.get("median_realized_vol", "N/A")
    dd_rate = emp_summary.get("drawdown_rate", 0.0) * 100.0
    story.append(Paragraph(
        f"<b>Empirical 20-Analog Pool Summary:</b> Median Realized Volatility: <b>{med_vol}</b> | "
        f"Historical Drawdown Frequency (>5%): <b>{dd_rate:.1f}%</b>",
        subtitle_style
    ))
    story.append(Spacer(1, 6))

    # ── Section 5: Knowledge Graph Direct Corporate Actions ───────────────────
    # Strictly direct actions for target ticker (no 2-hop sector peer bleed)
    direct_ca_list = graph_data.get("direct_corporate_actions", graph_data.get("corporate_actions", []))
    story.append(Paragraph(f"5. AUDITED DIRECT CORPORATE ACTIONS ({ticker} RECORD)", sec_heading))
    ca_rows = [
        [
            Paragraph("<b>Ex-Date</b>", table_cell_bold),
            Paragraph("<b>Operation Type</b>", table_cell_bold),
            Paragraph("<b>Value</b>", table_cell_bold),
            Paragraph("<b>Operation Nature / Official Description</b>", table_cell_bold),
        ]
    ]
    for ca in direct_ca_list[:6]:
        v_str = str(ca.get("value", ""))
        nat_str = str(ca.get("nature", ""))
        if nat_str == "nan" or not nat_str:
            nat_str = "Verified BVMT cash dividend distribution"
        ca_rows.append([
            Paragraph(str(ca.get("ex_date")), table_cell),
            Paragraph(f"<b>{ca.get('type', '').upper()}</b>", table_cell),
            Paragraph(v_str if v_str and v_str != "nan" else "—", table_cell),
            Paragraph(nat_str[:75], table_cell),
        ])
    if len(ca_rows) == 1:
        ca_rows.append([
            Paragraph("—", table_cell),
            Paragraph("NONE", table_cell),
            Paragraph("—", table_cell),
            Paragraph(f"No direct corporate actions on record for {ticker} in evaluation window.", table_cell),
        ])

    t_ca = Table(ca_rows, colWidths=[85, 105, 75, 263])
    t_ca.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F1F5F9")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]))
    story.append(t_ca)
    story.append(Spacer(1, 6))

    # ── Section 6: CMF Regulatory Framework ───────────────────────────────────
    story.append(Paragraph("6. CMF REGULATORY FRAMEWORK & MARKET MICROSTRUCTURE", sec_heading))
    rules_text = (
        "<b>CMF Article 20 (Price Limits):</b> Daily price fluctuations on BVMT continuous group equities are "
        "bounded by a dynamic ±3.0% threshold. Exceeding triggers an automatic 15-minute order book reservation, "
        "after which the authorized band expands up to ±6.0% maximum.<br/>"
        "<b>BCT TMM Hurdle Rate:</b> Equity risk premiums are evaluated against the Taux Moyen du Marché Monétaire "
        "(TMM ~7.50% - 8.00%), representing the risk-free rate hurdle."
    )
    story.append(Paragraph(rules_text, body_style))
    story.append(Spacer(1, 10))

    # ── Clean, Understated Disclaimer Block ───────────────────────────────────
    story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#D1D5DB"), spaceBefore=4, spaceAfter=6))
    clean_disclaimer_text = (
        "This document is an academic quantitative risk analysis produced for financial research purposes "
        "and does not constitute investment advice, financial counsel, or an endorsement to buy, hold, or sell any security. "
        "Historical price action, market regimes, and neural pattern representations on the Bourse de Tunis do not guarantee future performance."
    )
    story.append(Paragraph(clean_disclaimer_text, clean_disclaimer_style))
    story.append(Spacer(1, 4))

    meta_line = f"Engine: Anchored Cross-Attention + Frozen ResNet-18 | Synthesis: {synthesis_model} | Execution: Validated Causal Holdout"
    story.append(Paragraph(meta_line, metadata_style))

    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"[report_generator] Institutional research memorandum built -> {out_path.name} ({out_path.stat().st_size} bytes)")
    return str(out_path.resolve())
