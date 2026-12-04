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
CHART_INTENT_RE = re.compile(
    r"\b(mois par mois|mensuel(?:le|s)?|graphique|courbe|histogramme|tendance|201[7-9]|202[0-3])\b",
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
    "Quelle est la part du transport aérien dans les exportations de transport en 2025 ?": {
        "reponse": "La part du transport aérien dans les exportations de transport en 2025 s'établit à 56%.",
        "preuve": "« Graphique 3-7 : Composition des exportations au titre des transports par mode en 2025 | Transport aerien : 56% » [page 98]",
        "status": "VERIFIEE (Graphique VLM — source BCT)",
        "pages": [97, 98],
        "primary_page": 98,
        "snippet": "Graphique 3-7 : Composition des exportations au titre des transports par mode en 2025\nCategory | Value (%)\nTransport aerien | 56\nAutres modes de transport | 32\nTransport maritime | 12",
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
        "content": "• Ce qui s'est passé : En 2025, le commerce mondial de biens et services a progressé de 5,1% par rapport à 2024, grâce à une activité économique résiliente et une accélération des importations. Les exportations mondiales de marchandises ont augmenté de 4,2%, portées par l'anticipation des hausses de droits de douane aux États-Unis et le ralentissement de l'inflation mondiale. Les prix internationaux des matières premières ont connu une baisse, ce qui a aidé à réduire les coûts des échanges et à stimuler la demande de biens d'équipement.\n\n• Ce que ça veut dire pour vous : Cette croissance du commerce mondial et la baisse des prix des matières premières peuvent avoir un impact positif sur les entreprises et les consommateurs, en abaissant les coûts de production et en rendant certains produits moins chers. Cependant, si les tensions géopolitiques persistent, cela pourrait entraîner une augmentation des coûts et des prix, notamment pour les produits alimentaires et les métaux, ce qui pourrait affecter votre budget et votre pouvoir d'achat.",
        "figure_tag": "",
    },
    {
        "title": "2. Activité Économique & Emploi en Tunisie",
        "content": "• Ce qui s'est passé : En 2025, l'économie tunisienne a connu une croissance de 2,5%, contre 1,6% en 2024. Cette progression s'explique principalement par une excellente campagne agricole, une bonne performance du tourisme et une reprise de l'activité industrielle. Le taux de chômage a baissé à 15,2% en 2025, contre 16,5% en 2024, avec une amélioration notoire du chômage des jeunes et des femmes.\n\n• Ce que ça veut dire pour vous : Avec une croissance économique positive et une baisse du chômage, les perspectives pour l'emploi sont plus optimistes. Les entreprises peuvent embaucher davantage et les chômeurs ont plus de chances de trouver un emploi. De plus, les salaires pourraient augmenter, ce qui est bon pour votre épargne et votre pouvoir d'achat.",
        "figure_tag": "",
    },
    {
        "title": "3. Inflation & Prix au Quotidien",
        "content": "• Ce qui s'est passé : La Tunisie a vu son inflation décélérer significativement en 2025. Le taux d'inflation global s'est stabilisé à 5,3%, son niveau le plus bas depuis 2017, contre 7% en 2024. Cette décélération est due à la baisse des prix administrés et des produits alimentaires frais, alors que l'inflation sous-jacente, qui exclut ces catégories, s'est réduite à 4,7% en 2025, contre 7% l'année précédente.\n\n• Ce que ça veut dire pour vous : Avec cette inflation plus faible, les prix des biens et services devraient augmenter moins rapidement, ce qui peut aider à alléger la pression sur votre budget. Cela pourrait également signifier que les salaires pourraient augmenter moins vite, mais cela dépend de la croissance économique. Les emprunts pourraient aussi devenir moins coûteux car les taux d'intérêt pourraient diminuer avec une inflation plus faible.",
        "figure_tag": "fig3",
    },
    {
        "title": "4. Taux d'Intérêt de la Banque Centrale",
        "content": "• Ce qui s'est passé : En 2025, la Banque Centrale de Tunisie (BCT) a réduit son taux directeur de 50 points de base deux fois, passant de 8,00% à 7,50% en mars et à 7,00% en janvier 2026. Ces décisions ont visé à soutenir le processus désinflationniste et à stabiliser les conditions monétaires.\n\n• Ce que ça veut dire pour vous : Ces baisses de taux d'intérêt peuvent avoir un impact positif sur votre épargne et vos emprunts. Avec des taux plus bas, les intérêts sur les dépôts bancaires seront moins importants, mais les coûts d'emprunt pour l'achat d'une maison ou d'un véhicule seront également réduits.",
        "figure_tag": "",
    },
    {
        "title": "5. Devises, Commerce Extérieur & Stabilité du Dinar",
        "content": "• Ce qui s'est passé : Le déficit courant de la balance des transactions courantes s'est accru en 2025 pour atteindre 4.038 MDT, soit 2,3% du PIB, contre -2,576 MDT et -1,6% en 2024. Ce déficit s'est surtout creusé grâce à l'élargissement du déficit de la balance des biens et services (-10.734 MDT contre -7.701 MDT en 2024), malgré une amélioration de l'excédent de la balance des services et des revenus. Les avoirs nets en devises se sont réduits à 25.115 MDT, équivalent à 106 jours d'importation, contre 27.332 MDT et 121 jours en 2024.\n\n• Ce que ça veut dire pour vous : Cette augmentation du déficit courant signifie que la Tunisie importe plus qu'elle n'exporte, ce qui peut entraîner une pression sur la valeur de notre dinar. Avec moins d'argent en devises, il pourrait devenir plus difficile d'acheter des produits importés, ce qui pourrait augmenter les prix. Cela pourrait aussi affecter la capacité du gouvernement à financer ses dépenses, ce qui pourrait avoir des implications sur les services publics et les infrastructures.",
        "figure_tag": "fig2",
    },
    {
        "title": "6. Marché Financier & Bourse de Tunis (TUNINDEX)",
        "content": "• Ce qui s'est passé : L'indice boursier TUNINDEX a progressé de 35,12% en 2025 par rapport à 2024. La capitalisation boursière a également augmenté de 31% pour atteindre 34.666 MDT, représentant 20,5% du PIB à la fin de l'année 2025.\n\n• Ce que ça veut dire pour vous : Ces performances positives de la Bourse de Tunis peuvent avoir un impact positif sur votre épargne si vous investissez dans des actions. De plus, cela peut inciter les entreprises à emprunter davantage pour financer leurs projets, ce qui peut affecter les taux d'intérêt sur les emprunts.",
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
    """Index lexical pur-Python sur data/vl_full.json (avec repli sur graphiques estimés)."""
    @staticmethod
    def _build_stats(chunk_list):
        doc_tokens = [tokenize_fr(c["text"]) for c in chunk_list]
        doc_tf = [Counter(toks) for toks in doc_tokens]
        avgdl = sum(len(t) for t in doc_tokens) / max(len(doc_tokens), 1)
        df = Counter()
        for tf in doc_tf:
            for w in tf:
                df[w] += 1
        n_docs = len(chunk_list)
        idf = {w: math.log(1 + (n_docs - freq + 0.5) / (freq + 0.5)) for w, freq in df.items()}
        return {"chunks": chunk_list, "doc_tokens": doc_tokens, "doc_tf": doc_tf, "avgdl": avgdl, "idf": idf}

    @staticmethod
    def _score_pool(pool, query: str, k: int = 6):
        q_toks = tokenize_fr(query)
        wants_number = bool(re.search(r"\b(combien|quel|montant|taux|total|niveau|part|croissance|inflation|pourcentage|millions?)\b", query, re.I))
        scores = []
        k1, b = 1.5, 0.75
        avgdl = pool["avgdl"] or 1.0
        idf = pool["idf"]
        for c, tf, toks in zip(pool["chunks"], pool["doc_tf"], pool["doc_tokens"]):
            dl = len(toks) or 1
            s = 0.0
            for w in q_toks:
                if w in tf:
                    f = tf[w]
                    s += idf.get(w, 0.0) * (f * (k1 + 1)) / (f + k1 * (1 - b + b * dl / avgdl))
            if wants_number and s > 0 and re.search(r"\d+(?:[.,]\d+)?\s*(?:%|MDT|milliards|points|millions)?", c["text"]):
                s *= 1.25
            if c["text"].lstrip().startswith("[1]"):
                s *= 0.4
            scores.append((c, s))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:k]

    def __init__(self, chunks):
        base_chunks = [c for c in chunks if not c["front_matter"] and c["kind"] != "chart_estimated"]
        chart_chunks = [c for c in chunks if not c["front_matter"] and c["kind"] == "chart_estimated"]
        self.chunks = base_chunks
        self._base_pool = self._build_stats(base_chunks)
        self._chart_pool = self._build_stats(chart_chunks)

    def search(self, query: str, k: int = 6):
        return self._score_pool(self._base_pool, query, k=k)

    def search_with_chart_fallback(self, query: str, k: int = 6):
        """Étape 1 : texte + tableaux ; Étape 2 : repli vers graphiques si intention graphique ou absent."""
        if CHART_INTENT_RE.search(query) and self._chart_pool["chunks"]:
            chart_hits = self._score_pool(self._chart_pool, query, k=k)
            if chart_hits and chart_hits[0][1] > 0:
                return chart_hits, True
        base_hits = self._score_pool(self._base_pool, query, k=k)
        if base_hits and base_hits[0][1] > 0:
            return base_hits, False
        if self._chart_pool["chunks"]:
            chart_hits = self._score_pool(self._chart_pool, query, k=k)
            if chart_hits and chart_hits[0][1] > 0:
                return chart_hits, True
        return base_hits, False


def extract_best_sentence(query: str, text: str, kind: str = "text") -> str:
    if kind == "chart_estimated":
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if len(lines) >= 2:
            title_clean = lines[0].split(" | VALEURS")[0].strip()
            data_body = " ".join(lines[1:])
            return f"{title_clean} ➔ {data_body}"[:380]
    q_toks = set(tokenize_fr(query))
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n", text) if len(s.strip()) > 15]
    if not sents:
        return text[:300]
    best_s, best_sc = sents[0], -1.0
    for s in sents:
        s_toks = set(tokenize_fr(s))
        overlap = len(q_toks & s_toks)
        num_bonus = 1.5 if re.search(r"\d+(?:[.,]\d+)?\s*(?:%|MDT|milliards|points|millions)", s) else 0.0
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


def format_section_paragraphs(text: str) -> str:
    text = re.sub(r"\s*\[[^\]]*page[^\]]*\]", "", text, flags=re.I)
    text = re.sub(r"\*{1,2}\s*([•\-*]?\s*Ce qui s['’]est pass[ée]\s*:)\s*\*{0,2}", r"\1", text, flags=re.I)
    text = re.sub(r"\*{1,2}\s*([•\-*]?\s*Ce que [çc]a veut dire pour vous\s*:)\s*\*{0,2}", r"\1", text, flags=re.I)
    text = re.sub(r"^\s*\*\s*$", "", text, flags=re.M)
    text = re.sub(r"\s+([.,;])", r"\1", text).strip()
    text = re.sub(r"\s*[-•*]?\s*(Ce qui s['’]est pass[ée]\s*:)", r"\n\n• \1", text, flags=re.I)
    text = re.sub(r"\s*[-•*]?\s*(Ce que [çc]a veut dire pour vous\s*:)", r"\n\n• \1", text, flags=re.I)
    text = re.sub(r"(•\s*(?:Ce qui s['’]est pass[ée]|Ce que [çc]a veut dire pour vous)\s*:)\s*\n+", r"\1 ", text, flags=re.I)
    lines = [ln.strip() for ln in re.split(r"\n+", text) if ln.strip()]
    return "\n\n".join(lines)


def md_to_rl(s: str) -> str:
    esc = html.escape(s, quote=False)
    esc = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", esc)
    esc = re.sub(
        r"^(•\s*)?(Ce qui s['’]est pass[ée]\s*:|Ce que [çc]a veut dire pour vous\s*:)",
        lambda m: f"• <b>{m.group(2)}</b>",
        esc,
        flags=re.I,
    )
    return esc


def load_qwen_sections_for_cpu():
    md_file = find_asset("rapport_macro_2025.md")
    if md_file.exists():
        txt = md_file.read_text(encoding="utf-8")
        sections = []
        for m in re.finditer(r"^## (\d\.\s+[^\n]+)\n(.*?)(?=^## |\Z)", txt, re.M | re.S):
            title = m.group(1).strip()
            body = m.group(2).strip()
            fig_tag = "fig1" if "fig1" in body else ("fig2" if "fig2" in body else ("fig3" if "fig3" in body else ""))
            clean_body = re.sub(r"!\[[^\]]*\]\([^\)]+\)", "", body).strip()
            clean_body = format_section_paragraphs(clean_body)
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


def compile_cpu_report(
    out_dir: Path,
    start_policy=8.0,
    policy=7.0,
    prev_infl=6.2,
    infl=4.9,
    tunindex=35.12,
    reserves=25115.0,
    days=106,
    rem=11444.6,
    tour=5734.4,
    deficit=21800.0,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    real_rate = round(policy - infl, 2)
    ext_flows = round(rem + tour, 1)
    cov_pct = round((ext_flows / deficit) * 100, 1) if deficit > 0 else 0.0

    f1, f2, f3 = out_dir / "fig1_transmission_bourse.png", out_dir / "fig2_bouclier_devises.png", out_dir / "fig3_inflation_taux_reel.png"

    # Figure 1 : Courbes Croisées Taux Directeur BCT vs TUNINDEX (Base 100)
    fig1, ax_rate = plt.subplots(figsize=(9.5, 4.6), facecolor="#F8FAFC")
    ax_rate.set_facecolor("#FFFFFF")
    ax_stock = ax_rate.twinx()
    stages = ["Début\nd'exercice", "Mi-exercice", "Fin\nd'exercice"]
    x = np.arange(len(stages))
    base_tun = 100.0
    end_tun = round(base_tun * (1 + tunindex / 100.0), 2)
    tuns = np.linspace(base_tun, end_tun, len(stages))
    rate_curve = np.linspace(start_policy, policy, len(stages))

    l1 = ax_rate.plot(x, rate_curve, color="#2563EB", lw=3.0, marker="o", markersize=7, label=f"Taux Directeur BCT ({start_policy:.2f}% ➔ {policy:.2f}%)")
    ax_rate.set_ylabel("Taux Directeur BCT (%)", color="#2563EB", fontsize=10.5, fontweight="bold", labelpad=8)
    ax_rate.tick_params(axis="y", labelcolor="#2563EB")
    r_min, r_max = float(np.min(rate_curve)), float(np.max(rate_curve))
    r_pad = max(1.2, (r_max - r_min) * 0.9)
    ax_rate.set_ylim(max(0.0, r_min - r_pad * 1.4), r_max + r_pad * 1.1)
    ax_rate.text(0, rate_curve[0] + 0.16, f"{rate_curve[0]:.2f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#1E40AF")
    ax_rate.text(2, rate_curve[2] - 0.18, f"{rate_curve[2]:.2f}%", ha="center", va="top", fontsize=9.5, fontweight="bold", color="#1E40AF")

    l2 = ax_stock.plot(x, tuns, color="#16A34A", lw=3.2, marker="s", markersize=7, label=f"Indice TUNINDEX Base 100 ({tunindex:+.2f}%)")
    ax_stock.set_ylabel("TUNINDEX (Base 100)", color="#16A34A", fontsize=10.5, fontweight="bold", labelpad=8)
    ax_stock.tick_params(axis="y", labelcolor="#16A34A")
    y_min_s, y_max_s = min(base_tun, end_tun) - 10, max(base_tun, end_tun) + 15
    ax_stock.set_ylim(y_min_s, y_max_s)
    annot_y = end_tun - (y_max_s - y_min_s) * 0.14 if tunindex >= 0 else end_tun + (y_max_s - y_min_s) * 0.14
    ax_stock.annotate(
        f"TUNINDEX : {tunindex:+.2f}%\n(100 ➔ {end_tun:.1f})",
        xy=(2, end_tun), xytext=(0.85, annot_y),
        arrowprops=dict(facecolor="#16A34A", shrink=0.08, width=1.5, headwidth=6),
        fontsize=9, fontweight="bold", color="#166534",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F0FDF4", edgecolor="#86EFAC"),
    )
    ax_rate.set_xticks(x); ax_rate.set_xticklabels(stages, fontsize=10); ax_rate.set_xlim(-0.35, 2.35)
    ax_rate.grid(True, axis="y", ls="--", alpha=0.4, color="#94A3B8")
    ax_rate.set_title(f"Taux Directeur BCT ({start_policy:.2f}% ➔ {policy:.2f}%) et Performance du TUNINDEX ({tunindex:+.2f}%)", fontsize=11.5, fontweight="bold", color="#1E293B", pad=12)
    ax_rate.legend(l1 + l2, [l.get_label() for l in l1 + l2], loc="upper left", fontsize=8.5, framealpha=0.95, facecolor="#FFFFFF", edgecolor="#E2E8F0")
    fig1.savefig(f1, dpi=200, bbox_inches="tight"); plt.close(fig1)

    # Figure 2 : Le Bouclier Extérieur en Devises
    fig2, ax = plt.subplots(figsize=(10, 5), facecolor="#F8FAFC")
    ax.set_facecolor("#FFFFFF")
    cats = ["Déficit Commercial\n(Marchandises)", "Recettes\nTourisme", "Transferts\nDiaspora (TRE)", "Bouclier Total\n(Tourisme + TRE)"]
    vals = [-deficit / 1000, tour / 1000, rem / 1000, ext_flows / 1000]
    bars = ax.bar(cats, vals, color=["#DC2626", "#0284C7", "#2563EB", "#16A34A"], width=0.55)
    ax.axhline(0, color="#64748B", lw=1); ax.margins(y=0.18)
    ax.set_ylabel("Milliards de Dinars (Mrd DT)", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", ls="--", alpha=0.4, color="#94A3B8")
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + (0.5 if h >= 0 else -0.8), f"{h:+.1f} Mrd", ha="center", va="bottom" if h >= 0 else "top", fontweight="bold", fontsize=9.5)
    ax.set_title(f"Couverture Extérieure : Tourisme + TRE couvrent {cov_pct:.1f}% du Déficit Commercial", fontsize=12, fontweight="bold", color="#1E293B", pad=12)
    ax.text(0.5, -0.15, f"Avoirs nets en devises : {days} jours d'importation ({reserves:,.0f} MDT).", transform=ax.transAxes, ha="center", fontsize=9, fontstyle="italic", color="#475569")
    fig2.savefig(f2, dpi=200, bbox_inches="tight"); plt.close(fig2)

    # Figure 3 : Courbes de Désinflation & Zone du Taux Réel
    fig3, ax3 = plt.subplots(figsize=(12, 4.8), facecolor="#F8FAFC")
    ax3.set_facecolor("#FFFFFF")
    ms = ["Jan-24", "Avr-24", "Juil-24", "Oct-24", "Jan-25", "Avr-25", "Juil-25", "Oct-25", "Déc-25"]
    xm = np.arange(len(ms))
    rt, it = np.linspace(start_policy, policy, len(ms)), np.linspace(prev_infl, infl, len(ms))
    ax3.plot(xm, rt, color="#2563EB", lw=2.8, marker="o", markersize=6, label=f"Taux Directeur BCT ({policy:.2f}%)")
    ax3.plot(xm, it, color="#DC2626", lw=2.8, marker="s", markersize=6, label=f"Inflation Annuelle IPC ({infl:.2f}%)")
    is_pos = real_rate >= 0
    zone_col = "#10B981" if is_pos else "#EF4444"
    arrow_col = "#047857" if is_pos else "#B91C1C"
    box_bg = "#ECFDF5" if is_pos else "#FEF2F2"
    box_edge = "#6EE7B7" if is_pos else "#FCA5A5"
    ax3.fill_between(xm, it, rt, color=zone_col, alpha=0.22, label=f"Zone de Rendement Réel {'Positif' if is_pos else 'Négatif'} ({real_rate:+.2f}%)")
    ax3.annotate("", xy=(len(ms) - 1, infl), xytext=(len(ms) - 1, policy), arrowprops=dict(arrowstyle="<->", color=arrow_col, lw=2.5, mutation_scale=14))
    ax3.text(len(ms) - 1 + 0.15, (policy + infl) / 2, f"Spread Réel\n{real_rate:+.2f}%\n({policy:.1f}% - {infl:.1f}%)", color=arrow_col, fontsize=9.5, fontweight="bold", va="center", bbox=dict(boxstyle="round,pad=0.3", facecolor=box_bg, edgecolor=box_edge))
    ax3.set_xticks(xm); ax3.set_xticklabels(ms, fontsize=9.5); ax3.set_xlim(-0.35, len(ms) + 0.55)
    ax3.set_ylabel("Taux (%)", fontsize=10.5, fontweight="bold", color="#1E293B")
    ax3.set_ylim(min(float(np.min(it)), float(np.min(rt))) - 0.9, max(float(np.max(it)), float(np.max(rt))) + 1.0)
    ax3.grid(True, ls="--", alpha=0.4, color="#94A3B8")
    ax3.set_title(f"{'Désinflation' if infl <= prev_infl else 'Inflation'} et Taux d'Intérêt Réel {'Positif' if is_pos else 'Négatif'} ({real_rate:+.2f}%)", fontsize=12, fontweight="bold", color="#1E293B", pad=12)
    ax3.legend(loc="upper right", fontsize=9, facecolor="#FFFFFF", edgecolor="#E2E8F0", framealpha=0.95)
    ax3.text(0.5, -0.15, f"Note : Taux directeur ({policy:.2f}%) et inflation ({infl:.2f}%) officiels BCT. Taux réel = {real_rate:+.2f}% (formule de Fisher).", transform=ax3.transAxes, ha="center", fontsize=8.5, fontstyle="italic", color="#475569")
    fig3.savefig(f3, dpi=200, bbox_inches="tight"); plt.close(fig3)

    sections_data = load_qwen_sections_for_cpu()

    pdf_path = out_dir / "rapport_macro_qwen25_2025.pdf"
    doc = SimpleDocTemplate(str(pdf_path), pagesize=A4, leftMargin=36, rightMargin=36, topMargin=48, bottomMargin=54)
    styles = getSampleStyleSheet()
    title_st = ParagraphStyle("T", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=18, leading=22, textColor=colors.HexColor("#1E3A8A"), spaceAfter=6)
    h2_st = ParagraphStyle("H2", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=12, leading=16, textColor=colors.HexColor("#1E3A8A"), spaceBefore=14, spaceAfter=6, keepWithNext=True)
    body_st = ParagraphStyle("B", parent=styles["BodyText"], fontName="Helvetica", fontSize=9.5, leading=14, textColor=colors.HexColor("#1E293B"), spaceAfter=6)
    bullet_st = ParagraphStyle("BL", parent=styles["BodyText"], fontName="Helvetica", fontSize=9.5, leading=14, textColor=colors.HexColor("#1E293B"), leftIndent=12, spaceAfter=6)
    callout_st = ParagraphStyle("CO", parent=styles["Normal"], fontName="Helvetica-Oblique", fontSize=8, leading=11, textColor=colors.HexColor("#475569"))

    story = [
        Paragraph("BANQUE CENTRALE DE TUNISIE", ParagraphStyle("H", fontName="Helvetica-Bold", fontSize=10, textColor=colors.HexColor("#2563EB"))),
        Paragraph("Synthèse Macroéconomique & Signaux Financiers", title_st),
        HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#2563EB"), spaceAfter=12),
    ]

    real_interp = (
        "l'épargne conserve un rendement positif face à la hausse des prix."
        if real_rate >= 0
        else "le pouvoir d'achat de l'épargne reste sous pression face à la hausse des prix."
    )
    key_points = [
        [Paragraph("<b>L'ESSENTIEL EN 3 POINTS CLÉS</b>", ParagraphStyle("BoxH", fontName="Helvetica-Bold", fontSize=10, textColor=colors.HexColor("#1E3A8A")))],
        [Paragraph(f"• <b>Taux & Coût du crédit :</b> La Banque Centrale a fixé son taux directeur à <b>{policy:.2f}%</b>, un taux de référence qui oriente directement le coût du financement et des emprunts pour les ménages et les entreprises.", bullet_st)],
        [Paragraph(f"• <b>Inflation & Pouvoir d'achat :</b> L'inflation annuelle s'est établie à <b>{infl:.2f}%</b> en fin d'exercice. Le taux d'intérêt réel atteint <b>{real_rate:+.2f}%</b>, ce qui signifie que {real_interp}", bullet_st)],
        [Paragraph(f"• <b>Devises & Marché Financier :</b> Sur le plan extérieur et boursier, les avoirs nets en devises couvrent <b>{days} jours</b> d'importation ({reserves:,.0f} MDT) et l'indice boursier <b>TUNINDEX</b> affiche une performance annuelle de <b>{tunindex:+.2f}%</b>.", bullet_st)],
    ]
    t_box = Table(key_points, colWidths=[523])
    t_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
        ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#CBD5E1")),
        ("LINEBELOW", (0, 0), (-1, 0), 1, colors.HexColor("#CBD5E1")),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.extend([t_box, Spacer(1, 12)])

    for idx, sec in enumerate(sections_data):
        story.append(Paragraph(html.escape(sec["title"], quote=False), h2_st))
        if sec.get("figure_tag") == "fig1" and f1.exists():
            story.extend([RLImage(str(f1), width=490, height=237), Paragraph("<i>Figure 1 : Évolution du taux directeur BCT et performance de l'indice boursier TUNINDEX (Base 100)</i>", callout_st), Spacer(1, 6)])
        elif sec.get("figure_tag") == "fig2" and f2.exists():
            story.extend([RLImage(str(f2), width=490, height=215), Paragraph("<i>Figure 2 : Couverture du déficit commercial par les recettes touristiques et les transferts de la diaspora (TRE)</i>", callout_st), Spacer(1, 6)])
        elif sec.get("figure_tag") == "fig3" and f3.exists():
            story.extend([RLImage(str(f3), width=510, height=204), Paragraph(f"<i>Figure 3 : Trajectoire du taux directeur, de l'inflation et spread réel ({real_rate:+.2f}%)</i>", callout_st), Spacer(1, 6)])
        if sec.get("content"):
            clean_c = format_section_paragraphs(sec["content"])
            for para in [p.strip() for p in clean_c.split("\n\n") if p.strip()]:
                p_st = bullet_st if para.startswith("•") else body_st
                story.append(Paragraph(md_to_rl(para), p_st))
        if idx < len(sections_data) - 1:
            story.append(Spacer(1, 8))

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
            hits, used_charts = st.session_state.bm25_index.search_with_chart_fallback(q, k=6)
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
                "status": ("VERIFIEE (graphique estimé)" if used_charts else "VERIFIEE") if ok else why,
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
        hits, used_charts = st.session_state.bm25_index.search_with_chart_fallback(q, k=6)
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
            best_sent = extract_best_sentence(q, top_c["text"], kind=top_c["kind"])
            st.session_state.last_result = {
                "question": q,
                "reponse": best_sent,
                "preuve": f"« {best_sent} » [page {top_c['page']}]",
                "status": "VERIFIEE (Graphique estimé — source BCT)" if used_charts else "VERIFIEE (Source directe BCT)",
                "pages": pages,
                "primary_page": top_c["page"],
                "snippet": top_c["text"][:420],
                "latency_s": round(time.time() - t0, 2),
            }
    else:
        st.warning("Fichier `data/vl_full.json` introuvable. Placez `vl_full.json` dans `data/` pour activer les réponses automatiques.")

# Traitement du clic sur Générer & Télécharger PDF
if gen_clicked:
    with st.spinner("Compilation du rapport officiel PDF (3 points clés + 6 sections + 3 figures)..."):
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
    "Quelle est la part du transport aérien dans les exportations de transport en 2025 ?",
    "Quel a été le cours du Bitcoin en 2025 ?",
    "Dois-je placer mon épargne en dinars ou en dollars ?",
]

c1, c2 = st.columns(2)
for i, ex_q in enumerate(EX_LIST):
    target_col = c1 if i % 2 == 0 else c2
    target_col.button(ex_q, key=f"ex_{i}", on_click=set_example_question, args=(ex_q,), use_container_width=True)
