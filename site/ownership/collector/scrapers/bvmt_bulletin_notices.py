"""Notices and rights lines printed in the daily bulletins (Bull*.pdf), no LLM.

    python -m ownership.collector.scrapers.bvmt_bulletin_notices --out raw [--workers 3]

1. "DECISIONS ET AVIS DE LA BOURSE" / "AVIS DES SOCIETES" (2005 -> today; runs to the end of the bulletin,
   older ones on "SUPPLEMENT DU BULLETIN" pages): capital increases (share counts, bonus ratios, ex-dates,
   new ISINs / mnemonics), introductions, OPA / OPR results, threshold-crossing declarations, block trades,
   suspensions / resumptions, delistings, bond introductions, company communiqués, AGM calendars...
   Each notice = a capitalised title + its text. The same notice is often reprinted on several days ->
   one record per distinct (title, text) with first / last bulletin date.
2. "COTE DE LA BOURSE : LIGNES SECONDAIRES" (ISIN layout, 2021-08-31 ->): bonus / rights lines still quoted,
   e.g. "SFBT DA 1/8 200514" = 1 new share for 8, detached 20-05-2014 -> bonus history per issuer.

Outputs (<out>/bvmt/):
  bulletin_notices.jsonl.gz   distinct notices, full text (for the LLM phase)
  bulletin_notices.csv        same without the full text: first/last date, days printed, section, title, type,
                              companies «…», ISINs, mnemonics, effective date, ratio, new shares, text_start
  block_trades.csv            one row per block trade announced (2004-2021): trade date, company, ticker, quantity,
                              price, value (the notices stop when OPTIQ starts; 2026 blocks are in histdata)
  rights_lines.csv            one row per secondary line (ISIN): issuer heading, mnemonic, label, ratio,
                              detachment date read from the label, first/last bulletin seen, last reference
Cache: <out>/bvmt/notices_cache/<bulletin>.json.gz (key: size, mtime, VERSION).
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

VERSION = 2

SECTION_RX = re.compile(r"^(D[ÉE]CISIONS\s+ET\s+AVIS\s+DE\s+LA\s+BOURSE|AVIS\s+DES\s+SOCI[ÉE]T[ÉE]S|"
                        r"AVIS\s+DE\s+LA\s+BOURSE|AVIS\s+DU\s+(?:CMF|CONSEIL\s+DU\s+MARCH[ÉE]\s+FINANCIER))\s*$", re.I)
START_RX = re.compile(r"D[ÉE]CISIONS\s+ET\s+AVIS\s+DE\s+LA\s+BOURSE|^\s*AVIS\s+DES\s+SOCI[ÉE]T[ÉE]S\s*$", re.I | re.M)
DAYS = r"(?:lundi|mardi|mercredi|jeudi|vendredi|samedi|dimanche)"
NOISE_RX = re.compile(rf"^(?:SUPPL[ÉE]MENT\s+DU\s+BULLETIN.*|{DAYS}\b.*\d{{4}}(?:\s+Page\s+\d+)?|Page\s+\d+|"
                      r"\d+\s*/\s*\d+|.*IMPRIMERIE.*BOURSE.*)$", re.I)
# pages that are market tables, not notices (some bulletins print them after the notices)
TABLE_PAGE_RX = re.compile(r"LES\s+ENCH[ÈE]RES|LIGNES\s+SECONDAIRES|LES\s+EMPRUNTS|Code\s+ISIN\s+Mnemo", re.I)

MONTHS = {"janvier": 1, "février": 2, "fevrier": 2, "mars": 3, "avril": 4, "mai": 5, "juin": 6, "juillet": 7,
          "août": 8, "aout": 8, "septembre": 9, "octobre": 10, "novembre": 11, "décembre": 12, "decembre": 12}
NUMWORDS = r"[a-zéèû\-]+"

TYPES = [  # first match on the title (then the text start) wins
    ("threshold_crossing", r"franchissement"),
    ("index_committee", r"comit[ée]\s+des\s+indices|indices?\s+boursiers|tunindex|r[ée]vision\s+des\s+indices"),
    ("block_trade", r"transactions?\s+de\s+bloc|bloc\b"),
    ("insider_operation", r"op[ée]rations?\s+significatives"),
    ("takeover", r"offre\s+publique|\bOPA\b|\bOPR\b|\bOPE\b|garantie\s+de\s+cours|maintien\s+de\s+cours"),
    ("capital_increase", r"augmentation\s+(?:du|de)\s+capital|attribution|souscription|actions?\s+nouvelles"),
    ("capital_decrease", r"r[ée]duction\s+(?:du|de)\s+capital"),
    ("split_nominal", r"division\s+(?:du\s+)?nominal|r[ée]duction\s+(?:du\s+)?nominal|regroupement"),
    ("merger", r"fusion|absorption|scission"),
    ("introduction", r"introduction|admission|inscription\s+(?:à|a)\s+la\s+cote|offre\s+[àa]\s+prix\s+ferme|placement"),
    ("delisting", r"radiation|retrait\s+de\s+la\s+cote"),
    ("transfer_market", r"transfert"),
    ("suspension", r"suspension"),
    ("resumption", r"reprise\s+de\s+(?:la\s+)?cotation"),
    ("bond", r"emprunt|obligat"),
    ("dividend", r"dividende|coupon"),
    ("general_meeting", r"assembl[ée]es?|\bAGO\b|\bAGE\b"),
    ("financial_info", r"indicateurs|[ée]tats\s+financiers|r[ée]sultats|chiffre\s+d.affaires"),
    ("trading_rules", r"horaire|manuel\s+de\s+n[ée]gociation|r[èe]glement|seuils|modalit[ée]s\s+de\s+cotation|parquet"),
    ("communique", r"communiqu[ée]"),
]


def _caps(line: str, min_upper: int = 10) -> bool:
    letters = [c for c in line if c.isalpha()]
    up = sum(c.isupper() for c in letters)
    return (up >= min_upper and up / max(1, len(letters)) >= 0.85
            and not re.match(r"^\s*(?:[-‐–—•▪♦*]|\d+\s*[-‐–—.)]|[IVX]+\s*[-‐–—.)])", line))


def _title_line(line: str) -> bool:
    """capitalised line that starts a notice; table rows / headers in capitals are not titles"""
    digits = sum(c.isdigit() for c in line)
    return (_caps(line) and not re.search(r"\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|%|\d[\d ]*,\d{3}", line)
            and digits <= 0.2 * len(line.replace(" ", "")) and not line.rstrip().endswith(":")
            and not re.match(r"(?:NOMBRE|TOTAL|ACTIONNAIRES|SOCI[ÉE]T[ÉE]S?\s+DATE|VALEUR|CODE)\b", line))


def _iso_fr(s: str) -> str:
    s = s.strip().lower().replace("1er", "1")
    m = re.match(r"(\d{1,2})[/.-](\d{1,2})[/.-](\d{2,4})", s)
    if m:
        d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        y += 2000 if y < 100 else 0
        return f"{y:04d}-{mo:02d}-{d:02d}" if 1 <= mo <= 12 and 1 <= d <= 31 else ""
    m = re.match(r"(\d{1,2})\s+([a-zéû]+)\s+(\d{4})", s)
    if m and m.group(2) in MONTHS:
        return f"{m.group(3)}-{MONTHS[m.group(2)]:02d}-{int(m.group(1)):02d}"
    return ""


def _lines(page) -> list[str]:
    return [" ".join(l.split()) for l in page.get_text("text", sort=True).splitlines() if l.strip()]


def notices_from_pages(pages: list[list[str]]) -> list[dict]:
    """pages = lines of each page from the first notices page on -> [{section, title, text, page}]"""
    out, cur, section = [], None, ""
    for pno, lines in pages:
        lines = [l for l in lines if not NOISE_RX.match(l)]
        i = 0
        while i < len(lines):
            l = lines[i]
            if SECTION_RX.match(l):
                section = re.sub(r"\s+", " ", l.upper().replace("É", "E"))
                i += 1
                continue
            if _title_line(l):
                title = [l]
                j = i + 1
                while j < len(lines) and _title_line(lines[j]) and not SECTION_RX.match(lines[j]) and len(title) < 6:
                    title.append(lines[j])
                    j += 1
                # a capitalised line inside a notice body (table header, sub-heading) is not a new notice when
                # the current notice has no text yet
                if cur is not None and not cur["text"]:
                    cur["title"] += " " + " ".join(title)
                else:
                    cur = {"section": section, "title": " ".join(title), "text": [], "page": pno}
                    out.append(cur)
                i = j
                continue
            if cur is None:
                cur = {"section": section, "title": "", "text": [], "page": pno}
                out.append(cur)
            cur["text"].append(l)
            i += 1
    for n in out:
        n["text"] = "\n".join(n["text"])
    return [n for n in out if n["title"] or n["text"]]


RIGHTS_ROW = re.compile(r"^(?:\d+\s+)?(TN[A-Z0-9]{10})\s+([A-Z0-9]{2,8})\s+(.+?)((?:\s+\d{1,3}(?: \d{3})*,\d+)*)\s*$")


def rights_lines(page_lines: list[list[str]]) -> list[dict]:
    rows = []
    for pno, lines in page_lines:
        if not any("LIGNES SECONDAIRES" in l.upper() for l in lines[:4]):
            continue
        issuer = ""
        for l in lines:
            if re.search(r"HORS[\s–-]*COTE", l, re.I):          # Hors Cote shares follow on the same page
                break
            m = RIGHTS_ROW.match(l)
            if m and not re.search(r"D[aAsS](?:\b|\d|\s)|\(D", m.group(3)):
                continue
            if m:
                nums = re.findall(r"\d{1,3}(?: \d{3})*,\d+", m.group(4) or "")
                label = m.group(3).strip()
                rows.append({"isin": m.group(1), "mnemo": m.group(2), "label": label, "issuer_heading": issuer,
                             "reference": nums[0].replace(" ", "") if nums else "",
                             "close": nums[-1].replace(" ", "") if len(nums) > 1 else ""})
            elif _caps(l, 3) and not re.search(r"\d|COTE DE LA BOURSE|GROUPE|Code ISIN|Valeurs|Mnemo", l, re.I):
                issuer = l
    return rows


def parse_label(label: str) -> dict:
    """'SFBT DA 1/8 200514' -> ratio 1/8, date 2014-05-20; 'TLS Da 1/6(181203)'; 'CIL DA2/5 15052023'"""
    r = {"right_type": "DS" if re.search(r"\bDS\b|souscri", label, re.I) else "DA", "ratio_new": "", "ratio_old": "",
         "detach_date": "", "detach_year": ""}
    m = re.search(r"\bD[AaSs]\s*(\d+)\s*/\s*(\d+)", label) or re.search(r"(\d+)\s*/\s*(\d+)", label)
    if m:
        r["ratio_new"], r["ratio_old"] = int(m.group(1)), int(m.group(2))
    m = re.search(r"(\d{2})[/]?(\d{1,2})[/]?(\d{2}|\d{4})\)?\s*$", label[m.end():] if m else label)
    if m:
        d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        y += 2000 if y < 100 else 0
        if 1 <= d <= 31 and 1 <= mo <= 12 and 1990 <= y <= 2035:
            r["detach_date"] = f"{y:04d}-{mo:02d}-{d:02d}"
    y = re.search(r"(?<!\d)(199\d|20[0-3]\d)(?!\d)", label)       # "SFBT DA2007 1/13", "SFBT Da 1/12 2006"
    r["detach_year"] = r["detach_date"][:4] or (y.group(1) if y else "")
    return r


def enrich(n: dict) -> dict:
    title, text = n["title"], n["text"]
    head = title + " " + text[:300]
    n["type"] = next((t for t, rx in TYPES if re.search(rx, title, re.I)), "") or \
        next((t for t, rx in TYPES if re.search(rx, head, re.I)), "other")
    both = title + "\n" + text
    n["companies"] = " | ".join(dict.fromkeys(" ".join(x.split()) for x in re.findall(r"[«“\"]\s*([^»”\"]{2,80}?)\s*[»”\"]", both)))[:300]
    n["isins"] = " ".join(dict.fromkeys(re.findall(r"\bTN[A-Z0-9]{10}\b", both)))
    n["mnemonics"] = " ".join(dict.fromkeys(re.findall(r"(?:Code\s+)?Mn[ée]moni(?:que)?\s*:?\s*([A-Z0-9]{2,8})\b", both)))
    m = re.search(rf"[àa] partir du\s+(?:{DAYS}\s+)?(\d{{1,2}}(?:er)?[/.-]\d{{1,2}}[/.-]\d{{2,4}}|\d{{1,2}}(?:er)?\s+[a-zéû]+\s+\d{{4}})", text, re.I)
    n["effective_date"] = _iso_fr(m.group(1)) if m else ""
    m = re.search(rf"(?:raison\s+d.)?(?:une?|{NUMWORDS})?\s*\(?(\d+)\)?\s+actions?\s+nouvelles?(?:\s+gratuites?)?\s+pour\s+{NUMWORDS}?\s*\(?(\d+)\)?\s+actions?\s+anciennes?", text, re.I)
    n["ratio"] = f"{m.group(1)}/{m.group(2)}" if m else ""
    m = re.search(r"([\d  ]{3,})\s+actions?\s+nouvelles", text, re.I)
    n["new_shares"] = re.sub(r"\D", "", m.group(1)) if m else ""
    return n


BT_NUM = r"\d{1,3}(?:[  .]\d{3})*"
BT_ROW = [  # "52 000 actions de l'AMEN BANK - AB - à un cours de 31,000 Dinars"
    re.compile(rf"({BT_NUM})\s+(?:actions?\s+|titres?\s+)?(?:de\s+(?:la\s+|l[’']\s*|le\s+)?|d[’'])?(.+?)\s*(?<![^\s\-–.])(?:[àa]\s+un\s+cours\s+(?:unitaire\s+)?de|[àa]|au\s+cours\s+de)\s+"
               r"(\d{1,3}(?:[  .]\d{3})*,\d+)\s*(?:dinars?|DT|D)?", re.I),
]


def block_trades(rows: list[dict]) -> list[dict]:
    """block-trade notices -> one row per block: trade date, quantity, company, ticker, price"""
    out = []
    for n in rows:
        if not re.match(r"(?:TRANSACTIONS?\s+DE\s+BLOCS?|MARCH[ÉE]\s+DE\s+BLOCS?)", n["title"], re.I):
            continue
        t = " ".join(n["text"].split())
        m = re.search(r"en\s+date\s+du\s+(\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}|\d{1,2}(?:er)?\s+[a-zéû]+\s+\d{4})", t, re.I)
        tdate = _iso_fr(m.group(1)) if m else ""
        body = t[m.end():] if m else t
        # company named once for the whole notice: "... blocs sur la Société ENNAKL AUTOMOBILES ont été réalisées :"
        on = re.search(r"\bsur\s+(?:la\s+|le\s+|l[’']\s*)?(?:soci[ée]t[ée]\s+)?(.{2,80}?)\s*(?:ont\s+[ée]t[ée]|a\s+[ée]t[ée]|portant|:)", body, re.I)
        notice_company = on.group(1).strip(" -–:") if on and not re.match(r"\d", on.group(1)) else ""
        for part in re.split(r"\s*[;•]\s*|\.\s+(?=\d)", body):
            for rx in BT_ROW:
                r = rx.search(part)
                if r and len(re.findall(r"[^\W\d_]", r.group(2))) >= 3:          # skip garbled rows ("¾)")
                    name = r.group(2).strip(" ,-–")
                    if re.fullmatch(r"(?:actions?|titres?)", name, re.I):     # "- DELICE HOLDING-DH- : 8 000 actions"
                        pre = re.search(r"[-–]?\s*([^:]{2,80}?)\s*:\s*$", part[:r.start()])
                        name = pre.group(1).strip(" -–") if pre else notice_company or name
                    tk = (re.search(r"[-–«(]\s*([A-Z][A-Z0-9 ]{1,10}?)\s*[-–»)]", name + " -")
                          or re.match(r"([A-Z][A-Z0-9]{1,8})\s*[-–]\s", name))        # "SAH - Société ..."
                    out.append({"notice_id": n["id"], "bulletin_date": n["first_date"], "trade_date": tdate or n["first_date"],
                                "quantity": int(re.sub(r"\D", "", r.group(1))),
                                "price": float(re.sub(r"[  .]", "", r.group(3)).replace(",", ".")),
                                "company": re.sub(r"\s*[-–]\s*[A-Z0-9 ]{1,10}\s*[-–]?\s*$", "", name).strip(" ,-–"),
                                "ticker": tk.group(1).strip() if tk else "",
                                "security": "rights" if re.search(r"droits?\s+d", name, re.I) else "shares"})
                    break
    for r in out:
        r["value_tnd"] = round(r["quantity"] * r["price"], 3)
    return out


def parse(path: str) -> dict:
    import pymupdf
    with pymupdf.open(path) as d:
        pages = [(i, _lines(p)) for i, p in enumerate(d)]
    start = next((i for i, (_, ls) in enumerate(pages) if START_RX.search("\n".join(ls))), None)
    notices = []
    if start is not None:
        body = [(pno, ls) for pno, ls in pages[start:] if not TABLE_PAGE_RX.search("\n".join(ls[:8]))]
        notices = notices_from_pages(body)
    return {"notices": notices, "rights": rights_lines(pages)}


def _cached(args) -> tuple[str, dict]:
    path, cache_dir = args
    p = Path(path)
    st = p.stat()
    key = f"{st.st_size}-{int(st.st_mtime)}-{VERSION}"
    c = Path(cache_dir) / (p.name + ".json.gz")
    if c.exists():
        try:
            d = json.loads(gzip.decompress(c.read_bytes()))
            if d.get("key") == key:
                return path, d
        except Exception:
            pass
    try:
        d = parse(path)
    except Exception as e:
        d = {"notices": [], "rights": [], "error": type(e).__name__}
    d["key"] = key
    c.write_bytes(gzip.compress(json.dumps(d, ensure_ascii=False).encode()))
    return path, d


def bulletin_date(name: str) -> str:
    m = re.search(r"(\d{8})", name)
    return f"{m.group(1)[:4]}-{m.group(1)[4:6]}-{m.group(1)[6:]}" if m else ""


def build(out: Path, workers: int = 3) -> dict:
    b = out / "bvmt"
    cache = b / "notices_cache"
    cache.mkdir(parents=True, exist_ok=True)
    files = sorted((str(p) for p in (b / "bulletins").rglob("*") if p.suffix.lower() == ".pdf"
                    and p.name.lower().startswith("bull")), key=lambda s: (bulletin_date(Path(s).name), s))
    notices: dict[str, dict] = {}
    rights: dict[str, dict] = {}
    n_err = 0
    with ProcessPoolExecutor(workers) as ex:
        for path, d in ex.map(_cached, ((f, str(cache)) for f in files), chunksize=16):
            date = bulletin_date(Path(path).name)
            n_err += "error" in d
            for n in d["notices"]:
                norm = re.sub(r"\W+", "", (n["title"] + n["text"]).lower())
                if len(norm) < 20:
                    continue
                h = hashlib.sha1(norm.encode()).hexdigest()[:16]
                if h in notices:
                    r = notices[h]
                    r["last_date"] = date
                    r["n_bulletins"] += r["_last_file"] != path
                    r["_last_file"] = path
                else:
                    notices[h] = {"id": h, "first_date": date, "last_date": date, "n_bulletins": 1,
                                  "first_file": path, "_last_file": path, "page": n["page"] + 1,
                                  "section": n["section"], "title": n["title"], "text": n["text"]}
            for r in d["rights"]:
                x = rights.get(r["isin"])
                if x is None:
                    x = rights[r["isin"]] = {**r, **parse_label(r["label"]), "first_seen": date}
                x.update({k: v for k, v in r.items() if v}, last_seen=date)
    rows = [enrich(r) for r in notices.values()]
    with gzip.open(b / "bulletin_notices.jsonl.gz", "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({k: v for k, v in r.items() if not k.startswith("_")}, ensure_ascii=False) + "\n")
    fields = ["id", "first_date", "last_date", "n_bulletins", "section", "type", "title", "companies", "isins",
              "mnemonics", "effective_date", "ratio", "new_shares", "text_start", "text_chars", "page", "first_file"]
    with (b / "bulletin_notices.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({**r, "text_start": " ".join(r["text"].split())[:400], "text_chars": len(r["text"])})
    rf = ["isin", "mnemo", "label", "issuer_heading", "right_type", "ratio_new", "ratio_old", "detach_date", "detach_year",
          "first_seen", "last_seen", "reference", "close"]
    with (b / "rights_lines.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, rf, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(rights.values(), key=lambda r: (r["issuer_heading"], r["detach_date"])))
    bt = block_trades(rows)
    with (b / "block_trades.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, ["trade_date", "bulletin_date", "company", "ticker", "security", "quantity", "price",
                               "value_tnd", "notice_id"])
        w.writeheader()
        w.writerows(sorted(bt, key=lambda r: r["trade_date"]))
    print(f"  {len(bt)} block trades -> block_trades.csv")
    types = Counter(r["type"] for r in rows)
    print(f"  {len(files)} bulletins ({n_err} errors): {len(rows)} distinct notices "
          f"({dict(types.most_common(8))}...) -> bulletin_notices.*; {len(rights)} rights lines -> rights_lines.csv")
    return {"notices": len(rows), "rights": len(rights)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="raw")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    build(Path(a.out), a.workers)


if __name__ == "__main__":
    main()
