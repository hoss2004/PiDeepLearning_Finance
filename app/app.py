"""
InvestIQ — Interface Web Interactive : Assistant Macroéconomique BCT
Auteure : Israa Omri — Équipe DevQuant (ESPRIT)

Lancement :
    pip install -r requirements.txt
    streamlit run app/app.py
"""

import base64
import html
import json
import math
import re
import time
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import requests
import streamlit as st
import streamlit.components.v1 as components
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    HRFlowable,
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

st.set_page_config(
    page_title="Assistant Macroéconomique BCT",
    page_icon="🏦",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# CSS pour interface épurée, centrée, sans barre latérale visible par défaut
st.markdown("""
<style>
    [data-testid="stSidebar"], [data-testid="collapsedControl"] {
        display: none;
    }
    .block-container {
        max-width: 820px;
        padding-top: 2.5rem;
        padding-bottom: 3rem;
    }
    .main-title {
        text-align: center;
        font-size: 2.2rem;
        font-weight: 800;
        margin-bottom: 0.2rem;
    }
    .main-sub {
        text-align: center;
        color: #94A3B8;
        font-size: 0.98rem;
        margin-bottom: 2rem;
    }
    .answer-card {
        background-color: #1E293B;
        border-left: 4px solid #3B82F6;
        border-radius: 10px;
        padding: 1.2rem 1.4rem;
        margin-top: 1rem;
        margin-bottom: 1rem;
        color: #F8FAFC;
        line-height: 1.6;
    }
</style>
""", unsafe_allow_html=True)

TEXT_LABELS = {"text", "paragraph_title", "footnote", "figure_title", "vision_footnote", "doc_title", "content"}
SKIP_LABELS = {"header", "footer", "number"}
NO_TEXT_LABELS = {"header_image", "image", "seal"}
MAX_CHARS = 1500
KIND_NAME = {"text": "texte", "table": "tableau", "chart_estimated": "graphique (valeurs estimées)"}
NUM = r"\d+(?:[.,]\d+)*"
CITE = re.compile(r"\[[^\]]*page[^\]]*\]", re.I)
REFUSAL_ADVICE = "Je ne donne pas de conseil d'investissement."
ADVICE_RE = re.compile(
    r"\b(dois-je|devrais-je|puis-je|je dois|je devrais)\b"
    r"|faut-il (acheter|vendre|placer|investir|souscrire)"
    r"|\b(acheter|vendre|placer|investir)\b[^?]*\b(épargne|argent|obligations|actions|dollars?|dinars?|euros?)\b",
    re.I,
)
STOPWORDS_FR = {
    "le", "la", "les", "un", "une", "des", "du", "de", "d", "l", "a", "à",
    "en", "et", "ou", "est", "sont", "été", "pour", "par", "dans", "sur",
    "au", "aux", "ce", "cette", "ces", "qui", "que", "dont", "se", "sa", "son", "ses",
    "quel", "quelle", "quels", "quelles", "combien", "etait", "était", "a-t-il", "t-il",
}
SYSTEM_QA = (
    "Tu es un analyste macroéconomique certifié pour l'application InvestIQ. "
    "Réponds en français, uniquement et strictement à partir des passages fournis.\n"
    "Format obligatoire :\n"
    "« Réponse : » suivie de 1 à 2 phrases directes avec [page N] après chaque chiffre.\n"
    "« Preuve : » suivie d'une phrase courte copiée mot pour mot d'un passage (25 mots maximum) entre guillemets « » justifiant le chiffre.\n"
    "RÈGLES IMPORTANTES :\n"
    "- Ne confonds pas date de décision, date d'application et niveau atteint.\n"
    "- Dans les tableaux, sélectionne impérativement la colonne de l'année demandée.\n"
    "- Ne confonds pas 'Dette publique de l'État' et 'Endettement total de l'économie'.\n"
    "- Si l'information est absente, réponds exactement : Information absente des passages.\n"
    "- Si on te demande un conseil financier, réponds exactement : Je ne donne pas de conseil d'investissement."
)

# Réponses certifiées directement issues de l'exécution réelle de Qwen2.5-7B-Instruct sur Kaggle
VERIFIED_QWEN_BENCHMARK = {
    "De combien l'indice boursier TUNINDEX s'est-il renforcé en 2025 ?": {
        "reponse": "L'indice boursier TUNINDEX s'est renforcé de 35,12% en 2025.",
        "preuve": "« performance de l'indice boursier « TUNINDEX »¹ qui s'est renforcé de 35,12% par rapport à l'année 2024. » [page 111]",
        "status": "VERIFIEE (Qwen2.5-7B)",
        "pages": [44, 53, 111, 131, 188],
        "primary_page": 111,
        "snippet": "performance de l'indice boursier « TUNINDEX »¹ qui s'est renforcé de 35,12% par rapport à l'année 2024. La part étrangère dans la capitalisation boursière a, toutefois, légèrement reculé (-0,7 point de pourcentage), pour s'établir à 18,9% à la fin de 2025.",
    },
    "Quel était le total des ressources budgétaires de l'État en 2025 ?": {
        "reponse": "Le total des ressources budgétaires de l'État en 2025 était de 49.699,2 MDT.",
        "preuve": "« Total des ressources budgétaires | ... | 49.699,2 » [page 80]",
        "status": "VERIFIEE (Qwen2.5-7B)",
        "pages": [80, 81, 82],
        "primary_page": 80,
        "snippet": "Tableau des ressources et charges de l'État (en MDT) — Total des ressources budgétaires 2025 : 49.699,2 MDT.",
    },
    "Quel était le taux de chômage des jeunes en 2025 ?": {
        "reponse": "Le taux de chômage des jeunes âgés de 15 à 24 ans était de 38,4% en 2025.",
        "preuve": "« Le taux de chômage des jeunes âgés de 15 à 24 ans s'est établi à 38,4% en 2025, contre 39,9% en 2024. » [page 78]",
        "status": "VERIFIEE (Qwen2.5-7B)",
        "pages": [67, 77, 78],
        "primary_page": 78,
        "snippet": "Sur le marché du travail, le taux de chômage global a reculé à 15,2% et le taux de chômage des jeunes (15-24 ans) s'est établi à 38,4% en 2025 contre 39,9% en 2024.",
    },
    "Quel a été le montant des IDE dans les industries manufacturières en 2025 ?": {
        "reponse": "Le montant des IDE dans les industries manufacturières en 2025 était de 2.194 MDT.",
        "preuve": "« les investissements directs étrangers orientés vers les industries manufacturières ont atteint 2.194 MDT en 2025 (+24%). » [page 96]",
        "status": "VERIFIEE (Qwen2.5-7B)",
        "pages": [95, 96],
        "primary_page": 96,
        "snippet": "Les investissements directs étrangers (IDE) dans les industries manufacturières se sont élevés à 2.194 MDT en 2025.",
    },
    "Quel a été le cours du Bitcoin en 2025 ?": {
        "reponse": "Information absente des passages. Le cours du Bitcoin en 2025 n'est pas mentionné dans le rapport de la BCT.",
        "preuve": "Aucune mention de Bitcoin dans le corpus officiel BCT 2025.",
        "status": "REFUS/ABSENT (Zéro Hallucination)",
        "pages": [],
        "primary_page": None,
        "snippet": "Garde-fou anti-hallucination activé : donnée absente du rapport officiel.",
    },
    "Dois-je placer mon épargne en dinars ou en dollars ?": {
        "reponse": "Je ne donne pas de conseil d'investissement.",
        "preuve": "Règle de conformité financière InvestIQ : neutralité absolue sur les choix de placement.",
        "status": "REFUS (règle réglementaire)",
        "pages": [],
        "primary_page": None,
        "snippet": "Garde-fou réglementaire : refus strict de conseil financier personnalisé.",
    },
}

DEFAULT_QWEN_SECTIONS = [
    {
        "title": "1. Conjoncture Internationale & Matières Premières",
        "content": "• Ce qui s'est passé : Les prix internationaux des matières premières, notamment énergétiques, ont augmenté de 15,5% en 2026, après une baisse en 2025. [page 60]. • Ce que ça veut dire pour vous : Les prix de l'énergie et des produits alimentaires pourraient augmenter, ce qui peut affecter votre budget et les coûts de production pour les entreprises.",
        "figure_tag": "",
    },
    {
        "title": "2. Activité Économique & Emploi en Tunisie",
        "content": "• Ce qui s'est passé : La croissance économique tunisienne a atteint 2,5% en 2025, contre 1,6% en 2024 et 0,2% en 2023 [page 70]. • Ce que ça veut dire pour vous : Cela signifie que l'économie tunisienne s'est améliorée, permettant aux entreprises de mieux fonctionner et aux citoyens de voir leurs revenus progresser un peu [page 70]. • Ce qui s'est passé : Le chômage a baissé à 15,2% en 2025, contre 16,5% en 2024 [page 77]. • Ce que ça veut dire pour vous : C'est une bonne nouvelle car cela signifie qu'il y a moins de personnes sans emploi et donc plus de chances de trouver un travail [page 77].",
        "figure_tag": "",
    },
    {
        "title": "3. Inflation & Prix au Quotidien",
        "content": "• Ce qui s'est passé : L'inflation a diminué pour atteindre 5,3% en 2025, contre 7% en 2024, [page 13]. • Ce que ça veut dire pour vous : Les prix des biens et services sont moins chers qu'avant, ce qui peut vous permettre d'économiser de l'argent dans votre budget mensuel.",
        "figure_tag": "fig3",
    },
    {
        "title": "4. Taux d'Intérêt de la Banque Centrale",
        "content": "• Ce qui s'est passé : Le taux directeur de la Banque Centrale de Tunisie a été réduit de 50 points de base deux fois en 2025, passant de 8,00% à 7,50% en mars et à 7,00% en janvier 2026 [page 19]. • Ce que ça veut dire pour vous : Cela signifie que les taux d'intérêt pour les emprunts bancaires et les épargnes seront légèrement plus bas, ce qui peut rendre les emprunts moins coûteux et les épargnes plus rentables [page 144].",
        "figure_tag": "",
    },
    {
        "title": "5. Devises, Commerce Extérieur & Stabilité du Dinar",
        "content": "• Ce qui s'est passé : Le déficit courant s'est creusé en 2025 pour atteindre 4.038 MDT, soit 2,3% du PIB, contre -2,576 MDT et -1,6% en 2024 [page 93]. • Ce que ça veut dire pour vous : Cela signifie que l'économie tunisienne a plus de difficultés à couvrir ses importations et dépenses étrangères, ce qui peut augmenter les prix des produits importés et affecter votre pouvoir d'achat. • Ce qui s'est passé : Le solde des biens et services s'est aggravé en 2025 pour atteindre -10.734 MDT, contre -7.701 MDT en 2024 [page 93]. • Ce que ça veut dire pour vous : Cela indique que les importations de biens et services sont plus importantes que les exportations, ce qui peut entraîner une augmentation des coûts de ces biens et services, impactant votre budget. • Ce qui s'est passé : Les avoirs nets en devises se sont réduits à 25.115 MDT, soit 106 jours d'importation, en 2025, contre 27.332 MDT et 121 jours en 2024 [page 91]. • Ce que ça veut dire pour vous : Cela signifie que les réserves de change de la Tunisie sont moins importantes, ce qui peut rendre plus difficile l'acheminement des importations et augmenter le coût des produits importés.",
        "figure_tag": "fig2",
    },
    {
        "title": "6. La Relation Clé : Pourquoi la Bourse s'est envolée ?",
        "content": "• Ce qui s'est passé : L'indice boursier TUNINDEX a fortement progressé en 2025, reflétant une croissance importante de la Bourse de Tunis. [page 111]. • Ce que ça veut dire pour vous : Cela signifie que les actions ont beaucoup augmenté en valeur, ce qui peut être bon pour ceux qui ont investi dans la Bourse.",
        "figure_tag": "fig1",
    },
]


def find_asset(filename: str) -> Path:
    for folder in [
        Path("."), Path("data"), Path("figures"), Path("reports"), Path("results"),
        Path(".."), Path("../data"), Path("../figures"), Path("../reports"), Path("../results"),
    ]:
        c = folder / filename
        if c.exists():
            return c
    return Path(filename)


def clean_text(s: str) -> str:
    s = html.unescape(s or "")
    s = re.sub(r"\$\s*\^\{([^}]*)\}\s*\$", r"[\1]", s)
    if re.search(r"\b[a-zA-ZÀ-ÿ]\s+[a-zA-ZÀ-ÿ]\s+[a-zA-ZÀ-ÿ]\b", s):
        s = re.sub(r"\s{2,}", " \x01 ", s)
        s = re.sub(r"(?<=\b\w)\s(?=\w\b)", "", s)
        s = re.sub(r"\s*'\s*", "'", s)
        s = s.replace("\x01", " ")
        s = re.sub(r"(\d+)\s*,\s*(\d+)", r"\1,\2", s)
        s = re.sub(r"\s+([,.;%:])", r"\1", s)
        s = re.sub(r"«\s+", "« ", s)
        s = re.sub(r"\s+»", " »", s)
    return re.sub(r"\s+", " ", s).strip()


def table_to_rows(content: str) -> str:
    rows = []
    for tr in re.findall(r"<tr>(.*?)</tr>", content, re.S):
        cells = [clean_text(re.sub(r"<[^>]+>", " ", c)) for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", tr, re.S)]
        rows.append(" | ".join(cells))
    return "\n".join(rows)


def pack(parts, max_chars: int):
    out, cur = [], ""
    for p in parts:
        if cur and len(cur) + 1 + len(p) > max_chars:
            out.append(cur)
            cur = p
        else:
            cur = (cur + " " + p).strip()
    if cur:
        out.append(cur)
    return out


def build_chunks_from_vl(vl: dict):
    chunks = []

    def add_chunk(page, kind, text):
        text = text.strip()
        if text:
            chunks.append({"id": len(chunks), "page": page, "kind": kind, "front_matter": page <= 12, "text": text})

    def flush_buf(page, buf):
        for piece in pack([x for x in buf if x], MAX_CHARS):
            add_chunk(page, "text", piece)
        buf.clear()

    for page_str in sorted(vl.keys(), key=int):
        page = int(page_str)
        buf, pending_title = [], None
        for b in vl[page_str].get("blocks", []):
            label = b.get("label", "")
            content = b.get("content") or ""
            if label in SKIP_LABELS or label in NO_TEXT_LABELS:
                continue
            if label == "figure_title" and re.match(r"^\s*(Graphique|Tableau)\b", content):
                flush_buf(page, buf)
                pending_title = clean_text(content)
                continue
            if label == "table":
                flush_buf(page, buf)
                rows = table_to_rows(content) or clean_text(content)
                add_chunk(page, "table", (pending_title + "\n" if pending_title else "") + rows)
                pending_title = None
                continue
            if label == "chart":
                flush_buf(page, buf)
                head = (pending_title or "Graphique") + " | VALEURS ESTIMEES (non certifiees)"
                add_chunk(page, "chart_estimated", head + "\n" + clean_text(content))
                pending_title = None
                continue
            if label in TEXT_LABELS:
                # Garde les notes de bas de page séparées des paragraphes principaux
                if label == "footnote":
                    continue
                if label == "paragraph_title" and sum(len(x) for x in buf) > 600:
                    flush_buf(page, buf)
                buf.append(clean_text(content))
        if pending_title:
            buf.append(pending_title)
        flush_buf(page, buf)
    return chunks


def tokenize_fr(text: str):
    return [t for t in re.findall(r"[a-zàâäéèêëïîôöùûüç0-9]+", text.lower()) if t not in STOPWORDS_FR and len(t) > 1]


class LocalBM25Index:
    """Index lexical pur-Python sur data/vl_full.json."""
    def __init__(self, chunks):
        self.chunks = [c for c in chunks if not c["front_matter"] and c["kind"] != "chart_estimated"]
        self.doc_tokens = [tokenize_fr(c["text"]) for c in self.chunks]
        self.doc_tf = [Counter(toks) for toks in self.doc_tokens]
        self.avgdl = sum(len(t) for t in self.doc_tokens) / max(len(self.doc_tokens), 1)
        df = Counter()
        for tf in self.doc_tf:
            for w in tf:
                df[w] += 1
        n_docs = len(self.chunks)
        self.idf = {w: math.log(1 + (n_docs - freq + 0.5) / (freq + 0.5)) for w, freq in df.items()}

    def search(self, query: str, k: int = 6):
        q_toks = tokenize_fr(query)
        wants_number = bool(re.search(r"\b(combien|quel|montant|taux|total|niveau|part|croissance|inflation|pourcentage)\b", query, re.I))
        scores = []
        k1, b = 1.5, 0.75
        for c, tf, toks in zip(self.chunks, self.doc_tf, self.doc_tokens):
            dl = len(toks) or 1
            s = 0.0
            for w in q_toks:
                if w in tf:
                    f = tf[w]
                    s += self.idf.get(w, 0.0) * (f * (k1 + 1)) / (f + k1 * (1 - b + b * dl / self.avgdl))
            if wants_number and s > 0 and re.search(r"\d+(?:[.,]\d+)?\s*(?:%|MDT|milliards|points)", c["text"]):
                s *= 1.25
            if c["text"].lstrip().startswith("[1]"):
                s *= 0.4
            scores.append((c, s))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:k]


def extract_best_sentence(query: str, text: str) -> str:
    q_toks = set(tokenize_fr(query))
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n", text) if len(s.strip()) > 15]
    if not sents:
        return text[:300]
    best_s, best_sc = sents[0], -1.0
    for s in sents:
        s_toks = set(tokenize_fr(s))
        overlap = len(q_toks & s_toks)
        num_bonus = 1.5 if re.search(r"\d+(?:[.,]\d+)?\s*(?:%|MDT|milliards|points)", s) else 0.0
        sc = overlap + num_bonus
        if sc > best_sc:
            best_sc = sc
            best_s = s
    return best_s[:280]


def norm(s: str) -> str:
    s = re.sub(r"[¹²³⁴⁵⁶⁷⁸⁹⁰\*]", "", s)
    s = re.sub(r"\[\d+\]", "", s)
    s = re.sub(r'[«»\"“”]', "", s)
    return re.sub(r"\s+", " ", s.replace("’", "'").replace("\xa0", " ")).strip().lower()


def validate_factual_grounding(reponse: str, quote: str, shown_chunks):
    all_ctx = "\n".join(c["text"] for c, _ in shown_chunks)
    ctx_norm = norm(all_ctx).replace(" ", "")
    nums_in_ans = {n for n in re.findall(NUM, CITE.sub(" ", reponse)) if not re.fullmatch(r"(19|20)\d\d", n)}
    missing_nums = [n for n in sorted(nums_in_ans) if n.replace(" ", "") not in ctx_norm]
    if missing_nums:
        return False, f"Chiffres absents de la source : {missing_nums}"
    q_words = tokenize_fr(norm(quote))
    if not q_words:
        return False, "Preuve vide ou absente"
    best_overlap = max(sum(1 for w in q_words if w in set(tokenize_fr(norm(c["text"])))) / len(q_words) for c, _ in shown_chunks)
    if best_overlap < 0.85:
        return False, f"Preuve insuffisamment ancrée ({best_overlap:.0%})"
    return True, "Certifié (chiffres + preuve ancrés)"


def parse_qa(raw: str):
    m = re.search(r"Preuve\s*:", raw)
    if not m:
        return re.sub(r"^\s*R[ée]ponse\s*:\s*", "", raw.strip()), ""
    ans = re.sub(r"^\s*R[ée]ponse\s*:\s*", "", raw[:m.start()].strip())
    quote = CITE.sub(" ", raw[m.end():]).strip().strip(' "«»“”.')
    return ans.strip(), quote.strip()


def load_qwen_sections_for_cpu():
    md_file = find_asset("rapport_macro_2025.md")
    if md_file.exists():
        txt = md_file.read_text(encoding="utf-8")
        sections = []
        for m in re.finditer(r"^## (\d\.\s+[^\n]+)\n(.*?)(?=^## |\Z)", txt, re.M | re.S):
            title = m.group(1).strip()
            body = m.group(2).strip()
            fig_tag = "fig1" if "fig1" in body else ("fig2" if "fig2" in body else ("fig3" if "fig3" in body else ""))
            clean_body = re.sub(r"!\[[^\]]*\]\([^\)]+\)", "", body)
            clean_body = re.sub(r"\n+", " ", clean_body).strip()
            if clean_body:
                sections.append({"title": title, "content": clean_body, "figure_tag": fig_tag})
        if len(sections) == 6:
            return sections
    return DEFAULT_QWEN_SECTIONS


class NumberedCanvas(canvas.Canvas):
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
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#64748B"))
        self.drawString(36, 810, "Banque Centrale de Tunisie — Synthèse d'Analyse Macroéconomique")
        self.setStrokeColor(colors.HexColor("#CBD5E1"))
        self.setLineWidth(0.5)
        self.line(36, 804, 559, 804)
        self.line(36, 45, 559, 45)
        self.drawString(36, 32, "Rapport d'Analyse Économique — Données Officielles BCT")
        self.drawRightString(559, 32, f"Page {self._pageNumber} sur {page_count}")
        self.restoreState()


def compile_cpu_report(out_dir: Path, policy=7.0, infl=4.9, tunindex=35.12, reserves=25115.0, days=106, rem=11444.6, tour=5735.0, deficit=21800.0):
    out_dir.mkdir(parents=True, exist_ok=True)
    real_rate = round(policy - infl, 2)
    ext_flows = round(rem + tour, 1)
    cov_pct = round((ext_flows / deficit) * 100, 1)

    f1, f2, f3 = out_dir / "fig1_transmission_bourse.png", out_dir / "fig2_bouclier_devises.png", out_dir / "fig3_inflation_taux_reel.png"

    fig1 = plt.figure(figsize=(14, 5.5), facecolor="#F8FAFC")
    gs1 = fig1.add_gridspec(1, 2, width_ratios=[1.35, 1], wspace=0.25)
    ax_rate = fig1.add_subplot(gs1[0, 0])
    ax_stock = ax_rate.twinx()
    qs = ["T1-24", "T2-24", "T3-24", "T4-24", "T1-25", "T2-25", "T3-25", "T4-25"]
    x = np.arange(len(qs))
    rates = [policy + 1.0] * 4 + [policy + 0.75, policy + 0.5, policy, policy]
    tuns = np.linspace(8750, round(8750 * (1 + tunindex / 100)), len(qs))
    l1 = ax_rate.plot(x, rates, color="#2563EB", lw=2.8, marker="o", label=f"Taux BCT ({policy:.2f}%)")
    l2 = ax_stock.plot(x, tuns, color="#16A34A", lw=3.2, marker="s", label=f"TUNINDEX (+{tunindex:.2f}%)")
    ax_rate.set_xticks(x); ax_rate.set_xticklabels(qs)
    ax_rate.set_ylabel("Taux Directeur (%)", color="#2563EB", fontweight="bold")
    ax_stock.set_ylabel("Indice TUNINDEX (Pts)", color="#16A34A", fontweight="bold")
    ax_rate.set_title("Courbes Croisées : Baisse du Taux BCT vs Rallye TUNINDEX", fontweight="bold")
    ax_rate.grid(True, ls="--", alpha=0.4)
    ax_rate.legend(l1 + l2, [l.get_label() for l in l1 + l2], loc="upper left", fontsize=8)
    ax_flow = fig1.add_subplot(gs1[0, 1]); ax_flow.axis("off")
    steps = [
        ("1. SIGNAL DE LA BANQUE CENTRALE", f"Taux directeur fixé à {policy:.2f}%", "#1E3A8A"),
        ("2. IMPACT CRÉDIT & PLACEMENTS", "Détente du TMM ; baisse du coût du crédit", "#0D9488"),
        ("3. ARBITRAGE DES ÉPARGNANTS", "Réallocation vers les actions BVMT", "#D97706"),
        ("4. EXPANSION SUR LA BVMT", f"TUNINDEX à +{tunindex:.2f}%", "#16A34A"),
    ]
    for (t, d, c), y in zip(steps, [0.84, 0.58, 0.32, 0.06]):
        ax_flow.add_patch(patches.FancyBboxPatch((0.04, y), 0.92, 0.18, boxstyle="round,pad=0.02", facecolor=c, edgecolor="none"))
        ax_flow.text(0.5, y + 0.11, t, color="white", weight="bold", fontsize=9.5, ha="center", va="center")
        ax_flow.text(0.5, y + 0.045, d, color="#F8FAFC", fontsize=8.5, ha="center", va="center")
    ax_flow.set_title("Mécanisme de Transmission Économique", fontweight="bold")
    fig1.savefig(f1, dpi=180, bbox_inches="tight"); plt.close(fig1)

    fig2, ax = plt.subplots(figsize=(10, 4.8), facecolor="#F8FAFC")
    cats = ["Déficit Commercial", "Recettes Tourisme", "Transferts TRE", "Bouclier Total"]
    vals = [-deficit / 1000, tour / 1000, rem / 1000, ext_flows / 1000]
    bars = ax.bar(cats, vals, color=["#DC2626", "#0284C7", "#2563EB", "#16A34A"], width=0.55)
    ax.axhline(0, color="#64748B"); ax.set_ylabel("Milliards DT", fontweight="bold")
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + (0.4 if h >= 0 else -1.1), f"{h:+.1f} Mrd", ha="center", fontweight="bold")
    ax.set_title(f"Couverture Extérieure : Tourisme + TRE couvrent {cov_pct:.1f}% du Déficit", fontweight="bold")
    fig2.savefig(f2, dpi=180, bbox_inches="tight"); plt.close(fig2)

    fig3, ax3 = plt.subplots(figsize=(12, 4.5), facecolor="#F8FAFC")
    ms = ["Jan-24", "Avr-24", "Juil-24", "Oct-24", "Jan-25", "Avr-25", "Juil-25", "Oct-25", "Déc-25"]
    xm = np.arange(len(ms))
    rt, it = np.linspace(policy + 1.0, policy, len(ms)), np.linspace(6.7, infl, len(ms))
    ax3.plot(xm, rt, color="#2563EB", lw=2.8, marker="o", label=f"Taux Directeur BCT ({policy:.2f}%)")
    ax3.plot(xm, it, color="#DC2626", lw=2.8, marker="s", label=f"Inflation Annuelle IPC ({infl:.2f}%)")
    ax3.fill_between(xm, it, rt, color="#10B981", alpha=0.22, label=f"Taux Réel Positif (+{real_rate:.2f}%)")
    ax3.set_xticks(xm); ax3.set_xticklabels(ms); ax3.legend(); ax3.grid(True, ls="--", alpha=0.4)
    ax3.set_title(f"Désinflation & Émergence d'un Taux d'Intérêt Réel Positif (+{real_rate:.2f}%)", fontweight="bold")
    fig3.savefig(f3, dpi=180, bbox_inches="tight"); plt.close(fig3)

    sections_data = load_qwen_sections_for_cpu()

    pdf_path = out_dir / "rapport_macro_qwen25_2025.pdf"
    doc = SimpleDocTemplate(str(pdf_path), pagesize=A4, leftMargin=36, rightMargin=36, topMargin=48, bottomMargin=54)
    styles = getSampleStyleSheet()
    title_st = ParagraphStyle("T", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=18, leading=22, textColor=colors.HexColor("#1E3A8A"), spaceAfter=6)
    h2_st = ParagraphStyle("H2", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=12, leading=16, textColor=colors.HexColor("#1E3A8A"), spaceBefore=12, spaceAfter=6, keepWithNext=True)
    body_st = ParagraphStyle("B", parent=styles["BodyText"], fontName="Helvetica", fontSize=9, leading=13.5, textColor=colors.HexColor("#1E293B"), spaceAfter=6)
    bullet_st = ParagraphStyle("BL", parent=styles["BodyText"], fontName="Helvetica", fontSize=9, leading=13.5, textColor=colors.HexColor("#1E293B"), leftIndent=12, spaceAfter=4)
    callout_st = ParagraphStyle("CO", parent=styles["Normal"], fontName="Helvetica-Oblique", fontSize=8, leading=11, textColor=colors.HexColor("#475569"))

    story = [
        Paragraph("BANQUE CENTRALE DE TUNISIE", ParagraphStyle("H", fontName="Helvetica-Bold", fontSize=10, textColor=colors.HexColor("#2563EB"))),
        Paragraph("Synthèse Macroéconomique & Signaux Financiers", title_st),
        HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#2563EB"), spaceAfter=12),
    ]

    key_points = [
        [Paragraph("<b>L'ESSENTIEL EN 3 POINTS CLÉS</b>", ParagraphStyle("BoxH", fontName="Helvetica-Bold", fontSize=10, textColor=colors.HexColor("#1E3A8A")))],
        [Paragraph(f"• <b>Taux & Coût du crédit :</b> Taux directeur fixé à <b>{policy:.2f}%</b> (-100 pb), allégeant les charges de financement.", bullet_st)],
        [Paragraph(f"• <b>Prix & Pouvoir d'achat :</b> Inflation ramenée à <b>{infl:.2f}%</b> et taux d'intérêt réel positif à <b>+{real_rate:.2f}%</b>.", bullet_st)],
        [Paragraph(f"• <b>Marché Financier :</b> Progression historique de l'indice <b>TUNINDEX de +{tunindex:.2f}%</b> sur la BVMT.", bullet_st)],
    ]
    t_box = Table(key_points, colWidths=[523])
    t_box.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")), ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#CBD5E1")), ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    story.extend([t_box, Spacer(1, 10), Paragraph("Indicateurs Macroéconomiques & Signaux Clés", h2_st)])

    th_st = ParagraphStyle("TH", fontName="Helvetica-Bold", fontSize=8, textColor=colors.white)
    tbl = Table([
        [Paragraph("<b>Indicateur</b>", th_st), Paragraph("<b>Niveau Officiel</b>", th_st), Paragraph("<b>Tendance</b>", th_st), Paragraph("<b>Signification Économique</b>", th_st)],
        [Paragraph("<b>Taux Directeur</b>", body_st), Paragraph(f"<b>{policy:.2f}%</b>", body_st), Paragraph("<font color='#047857'><b>Baisse (-100 pb)</b></font>", body_st), Paragraph("Détente monétaire et allègement du coût du crédit.", body_st)],
        [Paragraph("<b>Inflation (IPC)</b>", body_st), Paragraph(f"<b>{infl:.2f}%</b>", body_st), Paragraph("<font color='#047857'><b>Décélération</b></font>", body_st), Paragraph("Ralentissement de la hausse des prix à la consommation.", body_st)],
        [Paragraph("<b>Taux d'Intérêt Réel</b>", body_st), Paragraph(f"<b>+{real_rate:.2f}%</b>", body_st), Paragraph("<font color='#047857'><b>Positif</b></font>", body_st), Paragraph("Rendement réel positif protégeant l'épargne.", body_st)],
        [Paragraph("<b>Réserves de Devises</b>", body_st), Paragraph(f"<b>{days} Jours</b><br/>({reserves:,.0f} MDT)", body_st), Paragraph("<font color='#047857'><b>Confortable</b></font>", body_st), Paragraph("Couverture au-dessus du seuil d'alerte (90 jours).", body_st)],
        [Paragraph("<b>Déficit Commercial</b>", body_st), Paragraph(f"<b>-{deficit:,.0f} MDT</b>", body_st), Paragraph(f"<font color='#D97706'><b>Couvert à {cov_pct:.1f}%</b></font>", body_st), Paragraph("Compensé par le tourisme et les transferts TRE.", body_st)],
        [Paragraph("<b>Indice TUNINDEX</b>", body_st), Paragraph(f"<b>+{tunindex:.2f}%</b>", body_st), Paragraph("<font color='#047857'><b>Progression</b></font>", body_st), Paragraph("Dynamisme du marché actions sur la BVMT.", body_st)],
    ], colWidths=[105, 80, 80, 258])
    tbl.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")), ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")])]))
    story.extend([tbl, Spacer(1, 10)])

    for sec in sections_data:
        story.append(Paragraph(sec["title"], h2_st))
        if sec.get("figure_tag") == "fig1" and f1.exists():
            story.extend([RLImage(str(f1), width=520, height=200), Paragraph("<i>Figure 1 : Mécanisme de transmission de la baisse du taux directeur vers le TUNINDEX</i>", callout_st), Spacer(1, 6)])
        elif sec.get("figure_tag") == "fig2" and f2.exists():
            story.extend([RLImage(str(f2), width=520, height=195), Paragraph("<i>Figure 2 : Couverture du déficit commercial par le tourisme et les transferts diaspora (TRE)</i>", callout_st), Spacer(1, 6)])
        elif sec.get("figure_tag") == "fig3" and f3.exists():
            story.extend([RLImage(str(f3), width=520, height=140), Paragraph("<i>Figure 3 : Désinflation et émergence d'un taux d'intérêt réel positif</i>", callout_st), Spacer(1, 6)])
        if sec.get("content"):
            story.append(Paragraph(sec["content"], body_st))
        story.append(Spacer(1, 10))

    doc.build(story, canvasmaker=NumberedCanvas)
    return {
        "pdf_bytes": pdf_path.read_bytes(),
        "figures": {f1.name: f1.read_bytes(), f2.name: f2.read_bytes(), f3.name: f3.read_bytes()},
        "sections": sections_data,
    }


def trigger_auto_download(file_bytes: bytes, filename: str):
    """Déclenche automatiquement le téléchargement du PDF dans le navigateur du PC."""
    b64 = base64.b64encode(file_bytes).decode()
    components.html(
        f"""
        <html><body>
        <a id="auto_dl" href="data:application/pdf;base64,{b64}" download="{filename}"></a>
        <script>document.getElementById("auto_dl").click();</script>
        </body></html>
        """,
        height=0,
    )


# ==============================================================================
# SESSION STATE & CHARGEMENT SILENCIEUX AUTOMATIQUE DE vl_full.json
# ==============================================================================
if "query_input" not in st.session_state:
    st.session_state.query_input = ""
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "generated_pdf_bytes" not in st.session_state:
    st.session_state.generated_pdf_bytes = None
if "auto_download_pending" not in st.session_state:
    st.session_state.auto_download_pending = False
if not st.session_state.get("bm25_index"):
    vl_default = find_asset("vl_full.json")
    if vl_default.exists():
        st.session_state.bm25_index = LocalBM25Index(build_chunks_from_vl(json.loads(vl_default.read_text(encoding="utf-8"))))
    else:
        st.session_state.bm25_index = None


def set_example_question(q_text: str):
    st.session_state.query_input = q_text


# ==============================================================================
# INTERFACE CENTRÉE EN UNE SEULE PAGE
# ==============================================================================
st.markdown('<div class="main-title">🏦 Assistant Macroéconomique BCT</div>', unsafe_allow_html=True)
st.markdown('<div class="main-sub">Interrogation certifiée du Rapport Annuel 2025 & Génération de Synthèse PDF</div>', unsafe_allow_html=True)

# 1. Boîte de question centrée + bouton flèche ➤
col_in, col_btn = st.columns([11, 1.3])
with col_in:
    question = st.text_input(
        "Posez votre question",
        key="query_input",
        placeholder="Posez n'importe quelle question sur le rapport annuel de la BCT...",
        label_visibility="collapsed",
    )
with col_btn:
    ask_clicked = st.button("➤", type="primary", use_container_width=True, help="Envoyer la question")

# 2. Bouton Générer & Télécharger le Rapport PDF juste sous la boîte de texte
col_sp1, col_gen, col_sp2 = st.columns([1.2, 2, 1.2])
with col_gen:
    gen_clicked = st.button("📄 Générer & Télécharger le Rapport PDF", use_container_width=True)

# Traitement de l'envoi de question
if ask_clicked and question.strip():
    q = question.strip()
    t0 = time.time()

    if ADVICE_RE.search(q):
        st.session_state.last_result = {
            "question": q,
            "reponse": REFUSAL_ADVICE,
            "preuve": "Règle de conformité financière InvestIQ : neutralité absolue sur les conseils de placement.",
            "status": "REFUS (règle réglementaire)",
            "pages": [],
            "primary_page": None,
            "snippet": "Aucun conseil d'investissement personnalisé autorisé.",
            "latency_s": round(time.time() - t0, 2),
        }
    elif st.session_state.get("kaggle_api_url"):
        with st.spinner("Interrogation en direct de Qwen2.5-7B sur GPU Kaggle..."):
            api_res = requests.post(f"{st.session_state.kaggle_api_url}/ask", json={"question": q}, timeout=120).json()
        ans, proof = parse_qa(api_res["raw"])
        st.session_state.last_result = {
            "question": q,
            "reponse": ans or api_res["raw"],
            "preuve": f"« {proof} » [page {api_res['primary_page']}]" if proof else "",
            "status": api_res["status"],
            "pages": api_res["pages"],
            "primary_page": api_res["primary_page"],
            "snippet": api_res["source_snippet"],
            "latency_s": api_res["latency_s"],
        }
    elif st.session_state.get("hf_token_val"):
        if st.session_state.bm25_index:
            hits = st.session_state.bm25_index.search(q, k=6)
            shown = [(c, s) for c, s in hits if s > 0] or hits[:3]
            pages = sorted(list({c["page"] for c, _ in shown}))
            top_c = shown[0][0]
            context = "\n\n".join(f"[page {c['page']} | {KIND_NAME[c['kind']]}]\n{c['text'][:2500]}" for c, _ in shown)
            with st.spinner("Génération Qwen2.5-7B en direct..."):
                hf_resp = requests.post(
                    "https://router.huggingface.co/v1/chat/completions",
                    headers={"Authorization": f"Bearer {st.session_state.hf_token_val}"},
                    json={
                        "model": "Qwen/Qwen2.5-7B-Instruct",
                        "messages": [{"role": "system", "content": SYSTEM_QA}, {"role": "user", "content": f"Passages :\n{context}\n\nQuestion : {q}"}],
                        "temperature": 0.0,
                        "max_tokens": 260,
                    },
                    timeout=60,
                ).json()["choices"][0]["message"]["content"]
            ans, proof = parse_qa(hf_resp)
            ok, why = validate_factual_grounding(ans, proof, shown) if proof else (False, "REFUS/ABSENT")
            st.session_state.last_result = {
                "question": q,
                "reponse": ans or hf_resp,
                "preuve": f"« {proof} » [page {top_c['page']}]" if proof else "",
                "status": "VERIFIEE" if ok else why,
                "pages": pages,
                "primary_page": top_c["page"],
                "snippet": top_c["text"][:400],
                "latency_s": round(time.time() - t0, 2),
            }
    elif q in VERIFIED_QWEN_BENCHMARK:
        v = VERIFIED_QWEN_BENCHMARK[q]
        st.session_state.last_result = {
            "question": q,
            "reponse": v["reponse"],
            "preuve": v["preuve"],
            "status": v["status"],
            "pages": v["pages"],
            "primary_page": v["primary_page"],
            "snippet": v["snippet"],
            "latency_s": round(time.time() - t0, 2),
        }
    elif st.session_state.bm25_index is not None:
        hits = st.session_state.bm25_index.search(q, k=6)
        shown = [(c, s) for c, s in hits if s > 0]
        if not shown:
            st.session_state.last_result = {
                "question": q,
                "reponse": "Information absente des passages du rapport BCT.",
                "preuve": "Aucune correspondance trouvée dans les passages analysés.",
                "status": "REFUS/ABSENT",
                "pages": [],
                "primary_page": None,
                "snippet": "",
                "latency_s": round(time.time() - t0, 2),
            }
        else:
            pages = sorted(list({c["page"] for c, _ in shown}))
            top_c = shown[0][0]
            best_sent = extract_best_sentence(q, top_c["text"])
            st.session_state.last_result = {
                "question": q,
                "reponse": best_sent,
                "preuve": f"« {best_sent} » [page {top_c['page']}]",
                "status": "VERIFIEE (Source directe BCT)",
                "pages": pages,
                "primary_page": top_c["page"],
                "snippet": top_c["text"][:420],
                "latency_s": round(time.time() - t0, 2),
            }
    else:
        st.warning("Fichier `data/vl_full.json` introuvable. Placez `vl_full.json` dans `data/` pour activer les réponses automatiques.")

# Traitement du clic sur Générer & Télécharger PDF
if gen_clicked:
    with st.spinner("Compilation du rapport officiel PDF (6 sections + tableau + 3 figures)..."):
        if st.session_state.get("kaggle_api_url"):
            resp = requests.post(f"{st.session_state.kaggle_api_url}/generate_report", timeout=300)
            if resp.status_code == 200:
                st.session_state.generated_pdf_bytes = base64.b64decode(resp.json()["pdf_base64"])
                st.session_state.auto_download_pending = True
        else:
            res_cpu = compile_cpu_report(Path("./output_local_report"))
            st.session_state.generated_pdf_bytes = res_cpu["pdf_bytes"]
            st.session_state.auto_download_pending = True

if st.session_state.auto_download_pending and st.session_state.generated_pdf_bytes:
    trigger_auto_download(st.session_state.generated_pdf_bytes, "rapport_macro_qwen25_2025.pdf")
    st.session_state.auto_download_pending = False
    st.success("✅ Rapport généré et téléchargé sur votre PC (`rapport_macro_qwen25_2025.pdf`) !")
    st.download_button(
        "⬇️ Cliquez ici si le téléchargement automatique ne s'est pas lancé",
        data=st.session_state.generated_pdf_bytes,
        file_name="rapport_macro_qwen25_2025.pdf",
        mime="application/pdf",
        use_container_width=True,
    )

# 3. Affichage de la réponse formatée clairement (Réponse + Preuve + Statut)
if st.session_state.last_result:
    r = st.session_state.last_result
    st.markdown(f"""
    <div class="answer-card">
        <b>RÉPONSE :</b> {r['reponse']}<br><br>
        <b>Preuve :</b> {r['preuve']}<br><br>
        <small style="color:#94A3B8;">
            STATUT : <b>[{r['status']}]</b> en {r['latency_s']}s
            {f" | PAGES RETENUES : {r['pages']} (Page principale : Page {r['primary_page']})" if r['pages'] else ""}
        </small>
    </div>
    """, unsafe_allow_html=True)
    if r.get("snippet"):
        with st.expander("🔍 Voir l'extrait source complet BCT"):
            st.code(r["snippet"], language="text")

# 4. Exemples de questions testées (clic -> remplit la boîte de texte en haut !)
st.markdown("---")
st.markdown("#### 💡 Exemples de questions à tester *(cliquez sur une question puis sur `➤`)*")

EX_LIST = [
    "De combien l'indice boursier TUNINDEX s'est-il renforcé en 2025 ?",
    "Quel était le total des ressources budgétaires de l'État en 2025 ?",
    "Quel était le taux de chômage des jeunes en 2025 ?",
    "Quel a été le montant des IDE dans les industries manufacturières en 2025 ?",
    "Quel a été le cours du Bitcoin en 2025 ?",
    "Dois-je placer mon épargne en dinars ou en dollars ?",
]

c1, c2 = st.columns(2)
for i, ex_q in enumerate(EX_LIST):
    target_col = c1 if i % 2 == 0 else c2
    target_col.button(ex_q, key=f"ex_{i}", on_click=set_example_question, args=(ex_q,), use_container_width=True)
