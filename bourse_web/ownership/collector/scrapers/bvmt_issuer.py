"""Parse a Bourse de Tunis issuer page (…/en/<company>-information) into structured tables.

Each issuer page publishes, as of the last ordinary general meeting (OGM):
  1. Company information  (label/value table: ISIN, National Company Register id, sector, market…)
  3. Board of Directors   (Name or Corporate Name | Quality | Represented by | Term of mandate)
     External auditors    (Full Name | Term of mandate)
  4. Main Shareholders    (Name or Corporate Name | Number of shares | %)
  6. Capital Evolution    (Decision (EGM) | Nominal | Nature of the operation | …)
  plus a link 'View all publications' -> publications-societes?type_societe=<id>

Tables are recognised by their header words (English, French and Arabic variants), not by
position or CSS classes, so small layout changes don't break the parser. If a table is not
recognised, run with --debug to print every table found on the page.
"""
from __future__ import annotations

import re
from io import StringIO

import pandas as pd
from bs4 import BeautifulSoup

INFO_LABELS = {
    "company_name": r"company name|raison sociale|d[ée]nomination|الاسم",
    "creation_date": r"date of creation|date de cr[ée]ation|تاريخ التأسيس",
    "legal_form": r"legal form|forme juridique|الشكل القانوني",
    "rne_id": r"national company register|registre national des entreprises|identifiant unique|السجل الوطني",
    "sector": r"^sector$|^secteur|القطاع",
    "social_object": r"social object|objet social|الغرض",
    "address": r"corporate address|si[èe]ge social|adresse|العنوان",
    "phone": r"^phone|t[ée]l[ée]phone|الهاتف",
    "website": r"website|site web|الموقع",
    "email": r"e-?mail|البريد",
    "listing_date": r"listing date|date d.introduction|تاريخ الإدراج",
    "listing_modality": r"listing modality|modalit[ée] d.introduction",
    "listing_price": r"listing price|prix d.introduction",
    "isin": r"isin",
    "ticker": r"mnemonic|mn[ée]monique|ticker|الرمز",
    "market": r"^market$|^march[ée]$|السوق",
    "compartment": r"compartment|compartiment",
    "trading_method": r"trading method|mode de cotation",
    "listing_group": r"listing group|groupe de cotation",
    "special_legislation": r"special legislation|l[ée]gislation particuli",
    "share_capital": r"share capital|capital social|رأس المال",
    "shares_outstanding": r"number of (ordinary )?shares|nombre d.actions",
    "nominal": r"nominal value|valeur nominale",
}
INFO_RX = {k: re.compile(v, re.I) for k, v in INFO_LABELS.items()}

TABLE_KINDS = {   # every regex in the list must match some header cell; first match wins
    "shareholders": [r"name|nom|raison|الاسم|المساهم", r"shares|actions|الأسهم", r"%|pourcent|النسبة"],
    "board": [r"name|nom|raison|الاسم", r"quality|qualit[ée]|الصفة", r"term|mandat|durée|المدة"],
    "auditors": [r"full name|nom|الاسم", r"term|mandat|المدة"],
    "capital_history": [r"decision|d[ée]cision|القرار", r"nature|operation|op[ée]ration|العملية"],
    "committees": [r"committee|comit[ée]|اللجنة", r"president|pr[ée]sident|رئيس"],
    "key_figures": [r"key figures|chiffres? cl[ée]s|principaux chiffres|المؤشرات الرئيسية"],
    "indicators": [r"indicator|indicateur|ratio|المؤشر"],
    "securities": [r"nature of securities|nature des titres|نوع", r"number|nombre|العدد"],
    "instruments": [r"mnemonic|mn[ée]monique|الرمز", r"nature|type"],
    "contact": [r"e-?mail|البريد", r"phone|t[ée]l"],          # recognised but NOT stored (personal data)
}
LONG_TABLES = ("key_figures", "indicators")                 # year columns -> long format
SELF = re.compile(r"^\s*(himself|herself|itself|lui[- ]m[êe]me|elle[- ]m[êe]me|nom propre|-|–|نفسه|نفسها)?\s*$", re.I)
PERSON = re.compile(r"^\s*(m|mr|mrs|ms|mme|mlle|melle|dr|me|madame|monsieur)\b\.?\s*", re.I)


def is_person(name: str) -> bool:
    return bool(PERSON.match(name or ""))

OGM_DATE = re.compile(r"\b(?:OGM|AGO|AGE|EGM|ج\.ع\.ع)\s*[-–:]?\s*(\d{2}/\d{2}/\d{4})", re.I)
ISIN = re.compile(r"\bTN\d{10}\b")


def _clean(s) -> str:
    return " ".join(str(s).replace("\xa0", " ").split()) if s is not None and str(s) != "nan" else ""


def _num(s) -> float | None:
    """Numbers as printed on the site: '128 000 000', '64237531', '64.24', '0,244' (decimal comma),
    '-0,163', '5,4%'. A single comma is a DECIMAL comma (EPS '1,055' = 1.055); only a
    multi-group pattern like '1,637,504' is read as thousands separators."""
    s = _clean(s).replace(" ", "").replace("\u202f", "").replace("%", "")
    if not s or s in {"-", "–", "—", "NC", "nc", "n.c"}:
        return None
    s = s.replace("−", "-")
    if re.fullmatch(r"-?\d{1,3}(,\d{3}){2,}(\.\d+)?", s):
        s = s.replace(",", "")
    elif re.fullmatch(r"-?\d+,\d+", s):
        s = s.replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return None


def _header_text(df: pd.DataFrame) -> list[str]:
    cols = df.columns
    if isinstance(cols, pd.MultiIndex):
        return [" ".join(_clean(x) for x in c if not str(x).startswith("Unnamed")).strip() for c in cols]
    return [_clean(c) for c in cols]


def classify_table(df: pd.DataFrame) -> str | None:
    headers = " | ".join(_header_text(df)).lower()
    for kind, needs in TABLE_KINDS.items():
        if all(re.search(rx, headers, re.I) for rx in needs):
            return kind
    return None


def _date_before(table_tag) -> str:
    """OGM date printed just above a table ('OGM-' + '28/04/2026')."""
    texts = []
    node = table_tag
    for _ in range(8):
        node = node.find_previous(string=True)
        if node is None:
            break
        texts.append(str(node))
        m = OGM_DATE.search(" ".join(reversed(texts)))
        if m:
            d, mth, y = m.group(1).split("/")
            return f"{y}-{mth}-{d}"
    return ""


def parse_issuer_page(html: str, url: str = "") -> dict:
    soup = BeautifulSoup(html, "lxml")
    out = {"info": {"url": url}, "shareholders": [], "board": [], "auditors": [], "capital_history": [],
           "committees": [], "key_figures": [], "indicators": [], "securities": [], "instruments": [],
           "unrecognised_tables": 0}

    for t in soup.find_all("table"):
        try:
            df = pd.read_html(StringIO(str(t)), flavor="lxml", thousands=None)[0]
        except ValueError:
            continue
        kind = classify_table(df)
        # two-column label/value tables (company information block)
        if kind is None and df.shape[1] == 2 and not any(_header_text(df)[0].lower().startswith(w) for w in ("name", "nom")):
            rows = [_header_text(df)] + df.astype(str).values.tolist()
            for label, value in rows:
                for key, rx in INFO_RX.items():
                    if key not in out["info"] and rx.search(_clean(label)):
                        out["info"][key] = _clean(value)
                        break
            continue
        if kind is None:
            out["unrecognised_tables"] += 1
            continue
        as_of = _date_before(t)
        headers = _header_text(df)
        df.columns = headers
        records = [{h: _clean(v) for h, v in zip(headers, row)} for row in df.values.tolist()]
        if kind == "shareholders":
            name_h, shares_h, pct_h = _pick(headers, TABLE_KINDS["shareholders"])
            for r in records:
                name = r[name_h]
                if not name or re.match(r"^total", name, re.I):
                    continue
                out["shareholders"].append({"shareholder": name, "shares": _num(r[shares_h]), "pct": _num(r[pct_h]),
                                            "is_residual": bool(re.search(r"less than|moins de|autres|others|أقل من", name, re.I)),
                                            "as_of": as_of})
        elif kind == "board":
            name_h, qual_h, term_h = _pick(headers, TABLE_KINDS["board"])
            rep_h = next((h for h in headers if re.search(r"represent|repr[ée]sent|ممثل", h, re.I)), None)
            for r in records:
                member = r[name_h]
                if not member:
                    continue
                rep = r.get(rep_h, "") if rep_h else ""
                rep = "" if SELF.match(rep) else rep
                # the column means two different things on the site:
                #   person  | Represented by: ARAB BANK PLC   -> the person sits ON BEHALF OF that shareholder
                #   company | Represented by: Mr X            -> Mr X is the company's permanent representative
                on_behalf_of = rep if rep and is_person(member) and not is_person(rep) else ""
                represented_by = rep if rep and not on_behalf_of else ""
                out["board"].append({"member": member, "member_kind": "person" if is_person(member) else "organisation",
                                     "role": r[qual_h], "on_behalf_of": on_behalf_of, "represented_by": represented_by,
                                     "represented_by_raw": r.get(rep_h, "") if rep_h else "",
                                     "term": " ".join(r[term_h].split()), "as_of": as_of})
        elif kind == "auditors":
            name_h, term_h = _pick(headers, TABLE_KINDS["auditors"])
            for r in records:
                if r[name_h]:
                    out["auditors"].append({"auditor": r[name_h], "term": r[term_h]})
        elif kind == "contact":
            continue                           # shareholder-relations officer's email/phone: not collected
        elif kind == "committees":
            c_h, p_h = _pick(headers, TABLE_KINDS["committees"])
            out["committees"] += [{"committee": r[c_h], "president": r[p_h]} for r in records if r[c_h]]
        elif kind in LONG_TABLES:
            label_h = headers[0]
            for r in records:
                for h in headers[1:]:
                    if r[label_h]:
                        out[kind].append({"item": r[label_h], "period": h, "value_raw": r[h], "value": _num(r[h])})
        elif kind == "instruments":
            m_h, n_h = _pick(headers, TABLE_KINDS["instruments"])
            lab_h = next((h for h in headers if re.search(r"label|libell", h, re.I)), None)
            for r in records:
                if r[m_h]:
                    out["instruments"].append({"mnemonic": r[m_h], "label": r.get(lab_h, "") if lab_h else "", "nature": r[n_h]})
                    if re.search(r"equity|action|ordinary", r[n_h], re.I) and "ticker" not in out["info"]:
                        out["info"]["ticker"] = r[m_h]
        elif kind == "securities":
            out["securities"] += [{"nature": r[headers[0]], **{h: r[h] for h in headers[1:]}} for r in records if r[headers[0]]]
        else:
            out[kind].extend(records)

    text = soup.get_text(" ", strip=True)
    if out["info"].get("isin"):
        out["info"]["isin"] = re.sub(r"\s+", "", out["info"]["isin"])     # printed "TN00038 00 703"
    if "isin" not in out["info"]:
        m = ISIN.search(text)
        if m:
            out["info"]["isin"] = m.group(0)
    m = re.search(r"(?:general manager|directeur g[ée]n[ée]ral|pdg)\s*:?\s*((?:Mr|Mrs|Ms|M|Mme)\.?\s+[^\n|]{3,60}?)(?=\s{2,}|\s+(?:Board|Conseil)|$)", text, re.I)
    if m:
        out["info"]["general_manager"] = _clean(m.group(1))
    a = soup.find("a", href=re.compile(r"type_societe=\d+"))
    if a:
        out["info"]["type_societe"] = re.search(r"type_societe=(\d+)", a["href"]).group(1)
    return out


def _pick(headers: list[str], patterns: list[str]) -> list[str]:
    picked = []
    for rx in patterns:
        h = next((h for h in headers if re.search(rx, h, re.I) and h not in picked), headers[0])
        picked.append(h)
    return picked


def debug_tables(html: str):
    soup = BeautifulSoup(html, "lxml")
    for i, t in enumerate(soup.find_all("table")):
        try:
            df = pd.read_html(StringIO(str(t)), thousands=None)[0]
        except ValueError:
            continue
        print(f"--- table {i}: kind={classify_table(df)} shape={df.shape}")
        print("    headers:", _header_text(df))
        print(df.head(3).to_string()[:600])
