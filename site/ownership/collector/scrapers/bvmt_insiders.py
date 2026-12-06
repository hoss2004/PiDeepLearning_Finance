"""Insider-transaction declarations ("Déclaration des opérations significatives réalisées par les personnes
exerçant des responsabilités dirigeantes et les personnes qui leur sont liées") -> rows, no LLM.

    python -m ownership.collector.scrapers.bvmt_insiders --out raw

Input: PDFs from `bvmt filings --categories 3328` (filings/operations_significatives/) + filings_index.csv.
Form: 1 issuer · 2 declarant (name, legal representative for a company, nature of the link with the person
holding managerial responsibilities, e.g. "Membre du Conseil d'Administration", "Filiale de SOMOCER") ·
3 operations table: date, nature (acquisition / cession / ...), security, number, price, amount (TND).

Personal data in the form (address, phone, e-mail, ID / passport number) is deliberately NOT extracted.

Outputs (<out>/bvmt/):
  insider_declarations.csv   one row per declaration: issuer, declarant, representative, link, n_operations,
                             listing date/company, file, parse_status (form | no_operations | missing_issuer_or_declarant | text_only)
  insider_operations.csv     one row per operation: file, issuer, declarant, date, nature, security,
                             quantity, price, amount_tnd
"""
from __future__ import annotations

import argparse
import csv
import re
from collections import Counter
from pathlib import Path

INT = r"\d{1,3}(?:[  ]\d{3})*"
INT_COMMA = r"\d{1,3}(?:[  ,.]\d{3})*"    # "5,645" = 5645 shares: tried only if it makes quantity x price = amount
DEC = r"\d{1,3}(?:[  ]\d{3})*(?:,\d+)?"
DATE = r"\d{2}[/.-]\d{2}[/.-]\d{4}"
SECURITY = r"(?:Actions?(?:\s+(?!\d)[^\W\d_]+)?|Droits?\s+d(?:e|[’'])\s*(?:[^\W\d_]+)?|DA|DS|Obligations?|Titres?|Certificats?(?:\s+[^\W\d_]+)?)"
MONTHS = {"janv": 1, "fev": 2, "fév": 2, "mars": 3, "avr": 4, "mai": 5, "juin": 6, "juil": 7, "aout": 8, "août": 8,
          "sept": 9, "oct": 10, "ootobre": 10, "nov": 11, "dec": 12, "déc": 12}
MONTH_DATE = r"[A-Za-zéûÉ]{3,10}\s+\d{4}"                  # "Avril 2017" (monthly totals, 2017-2018)
# amount: loose (source typos such as "1 190 2011,000" are kept, amount_check then says 0)
_OP = r"({D})\s+(.+?)\s+({S})\s+({Q})\s+({P})\s+(\d[\d  ]*(?:,\d+)?)\s*$"
OP_ROWS = [re.compile(_OP.format(D=f"{DATE}|{MONTH_DATE}", S=SECURITY, Q=q, P=DEC), re.I) for q in (INT, INT_COMMA)]


def _num(s):
    s = re.sub(r"[  ]", "", s or "")
    try:
        return float(s.replace(",", ".")) if "," in s else int(s)
    except ValueError:
        return ""


def _text(path: Path) -> str:
    import pymupdf
    with pymupdf.open(path) as d:
        t = "\n".join(p.get_text("text", sort=True) for p in d)
    return "\n".join(" ".join(l.split()) for l in t.splitlines() if l.strip())


def _iso(d: str) -> str:
    m = re.fullmatch(r"([^\W\d_]+)\s+(\d{4})", d.strip())
    if m:                                                   # month only -> YYYY-MM
        mo = next((v for k, v in MONTHS.items() if m.group(1).lower().startswith(k)), None)
        return f"{m.group(2)}-{mo:02d}" if mo else d
    d = re.sub(r"[.-]", "/", d)
    return f"{d[6:]}-{d[3:5]}-{d[:2]}"


def parse(path: Path) -> tuple[dict, list[dict]]:
    t = _text(path)
    row = {"file": str(path), "parse_status": "text_only"}
    if not re.search(r"op[ée]rations significatives", t, re.I) or not re.search(r"d[ée]clarant", t, re.I):
        return row, []
    one = lambda rx: (lambda m: " ".join(m.group(1).split()).strip(" :.-;") if m else "")(re.search(rx, t, re.I))
    row["issuer"] = (one(r"soci[ée]t[ée]\s*[ée]\s?m\s?e\s?t\s?t\s?r\s?i\s?c\s?e\s*:?\s*(.+)")
                     or one(r"sur les actions de la soci[ée]t[ée]\s+[«\"]?([^\s,»\"]+)"))     # OPA variant
    decl = one(r"Identification du d[ée]clarant[ \t]*:?[ \t]*([^\n]*)")
    label = r"Nom(?:,|\s+et)?\s*pr[ée]nom(?:\s*(?:/|et|ou)\s*(?:d[ée]nomination sociale|raison sociale|adresse))?"
    if not decl:                                            # "- Nom, prénom : SOTEMAIL", "Nom et prénom/ dénomination sociale : IFICO"
        decl = one(label + r"\s*:[ \t]*([^,\n]+)")
    if not decl:                                            # "- Nom, prénom ROYAL GARDEN" (no colon)
        decl = one(r"-\s*" + label + r"[ \t]+(?!et\b|:)([^,\n:]+)\n")
    decl = re.sub(r"^" + label + r"\s*:?\s*", "", decl, flags=re.I)
    if not decl:                                            # company: "Raison ou dénomination sociale ... : X – <address>"
        decl = one(r"Raison ou d[ée]nomination sociale[^:\n]*:[ \t]*([^\n]+)")
        decl = re.split(r"\s+[–-]\s+|,", decl)[0]           # the address after the dash/comma is not kept
        if re.match(r"\s*\d", decl):                          # the line holds only an address -> not a name
            decl = ""
    if not decl:                                            # OPA variant: "- POWER BRANDS, déclare ce qui suit"
        decl = one(r"\n-\s*([^\n,]+),\s*d[ée]clare ce qui suit")
    row["declarant"] = decl.strip(" :.-")
    row["representative"] = one(r"Repr[ée]sent[ée]e? par\s+(.+?)(?:\s+en sa qualit[ée]|\n|$)")
    row["representative_role"] = one(r"en sa qualit[ée] de\s+(.+)")
    flat = " ".join(t.split())
    m = re.search(r"fonctions? exerc[ée]es? par le d[ée]clarant[^:]{0,40}:\s*(.{0,120}?)\s*(?:-\s*)?(?:Si le d[ée]clarant|$)", flat, re.I)
    row["declarant_function"] = m.group(1).strip(" .-") if m else ""      # 2017-2018 template: board seat, CEO...
    m = re.search(r"\bRC\s*(?:N°)?\s*:?\s*(B\d{6,}[A-Z0-9]*)", flat)
    row["declarant_rc"] = m.group(1) if m else ""                         # trade register no. of a company declarant
    links = []
    for x in re.findall(r"nature du lien[ \t]*:[ \t]*(.*?)(?=\n\s*(?:\d\s*\.|-\s|[^\w\s]?\s*S[’']il)|\Z)", t, re.I | re.S):
        x = " ".join(re.sub(r"S[’']il s[’']agit.*?nature du lien\s*:\s*", "", x, flags=re.I | re.S).split())
        x = re.split(r"\s*(?:\d\s*\.\s*)?D[ée]claration de l[’']op[ée]ration", x, flags=re.I)[0]
        if x and not re.match(r"\d\s*\.\s*D[ée]claration", x, re.I):
            links.append(x.strip(" .;"))
    row["link"] = " | ".join(x.strip(" .;") for x in links if x.strip(" .;"))[:300]
    ops = []
    for line in t.splitlines():
        line = re.sub(r",\s+(\d)", r",\1", re.sub(r"\s*\bDT\b", "", line))   # "10,010 DT", "961 000, 000"
        best = None
        for rx in OP_ROWS:
            m = rx.search(line)
            if m:
                q, pr, am = _num(re.sub(r"[,.]", "", m.group(4))), _num(m.group(5)), _num(m.group(6))
                ok = "" if not (q and pr and am) else int(abs(q * pr - am) <= 0.01 * am)
                if best is None or (ok == 1 and best[4] != 1):
                    best = (m, q, pr, am, ok)
        if best:
            m, q, pr, am, ok = best
            ops.append({"file": str(path), "issuer": row["issuer"], "declarant": row["declarant"],
                        "date": _iso(m.group(1)), "nature": m.group(2).strip(), "security": m.group(3),
                        "quantity": q, "price": pr, "amount_tnd": am, "amount_check": ok})
    row["n_operations"] = len(ops)
    row["parse_status"] = ("form" if ops and row["issuer"] and row["declarant"] else
                           "no_operations" if not ops else "missing_issuer_or_declarant")
    return row, ops


DECL_FIELDS = ["listing_date", "listing_company", "issuer", "declarant", "representative", "representative_role",
               "link", "declarant_function", "declarant_rc", "n_operations", "parse_status", "file", "url"]
OP_FIELDS = ["file", "issuer", "declarant", "date", "nature", "security", "quantity", "price", "amount_tnd",
             "amount_check"]          # 1 = quantity x price = amount within 1 %; 0 = inconsistent in the source


def build(out: Path) -> dict:
    b = out / "bvmt"
    idx = {}
    if (b / "filings_index.csv").exists():
        with (b / "filings_index.csv").open(encoding="utf-8") as f:
            idx = {str(Path(r["path"])): r for r in csv.DictReader(f) if r["category_id"] == "3328" and r["path"]}
    rows, ops = [], []
    for p in sorted((b / "filings" / "operations_significatives").rglob("*.pdf")):
        try:
            r, o = parse(p)
        except Exception as e:
            r, o = {"file": str(p), "parse_status": f"error: {type(e).__name__}"}, []
        meta = idx.get(str(p), {})
        r.update({"listing_date": meta.get("date", ""), "listing_company": meta.get("company", ""),
                  "url": meta.get("url", "")})
        rows.append(r)
        ops += o
    for name, fields, data in (("insider_declarations.csv", DECL_FIELDS, rows), ("insider_operations.csv", OP_FIELDS, ops)):
        with (b / name).open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(data)
    st = Counter(r["parse_status"] for r in rows)
    print(f"  {len(rows)} insider declarations ({dict(st)}), {len(ops)} operations -> insider_*.csv")
    return dict(st)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="raw")
    build(Path(ap.parse_args().out))


if __name__ == "__main__":
    main()
