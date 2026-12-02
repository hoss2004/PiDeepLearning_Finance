"""Run an LLM over text records (JORT notices) and keep only links whose quote is really in the text.

    LLM_PROVIDER=ollama LLM_MODEL=qwen3:14b python -m ownership.collector.extract.run --notices extract/gold/jort_sample.jsonl --out runs/qwen3_14b
    LLM_PROVIDER=vllm   LLM_MODEL=Qwen/Qwen3-14B-AWQ ...      (any OpenAI-compatible server: see graphkit/llm.py)

Output (resumable: notices already in relations.jsonl are skipped):
  <out>/relations.jsonl  one line per notice: id, model, seconds, error, relations (each with checks)
  <out>/relations.csv    one row per relation, flattened
Checks (deterministic, not the model's opinion): quote found in the text (exact after whitespace folding, else fuzzy >= 90),
subject / object names found in the text, enum values, numbers in range, person ids / ID-card numbers removed.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from rapidfuzz import fuzz

from ownership.collector.extract.schema import ACTIONS, GUIDE, KINDS, RELATIONS, SCHEMA, REPORT_SOURCES, guide_for, notice_prompt, prompt_for  # noqa: E402

TOOL = "extract_links"


def fold(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "")
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = s.replace("’", "'").replace("«", '"').replace("»", '"').replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", s).strip().lower()


def found(needle: str, hay_folded: str, threshold: int = 90) -> bool:
    q = fold(needle)
    if not q:
        return False
    return q in hay_folded or fuzz.partial_ratio(q, hay_folded) >= threshold


CIN = re.compile(r"\b(?:C\.?I\.?N\.?\s*(?:n°|no)?\s*:?\s*)?\d{8}\b", re.I)


def num(v):
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    t = re.sub(r"[\s  ]", "", str(v)).replace("DT", "").replace("D", "")
    if re.fullmatch(r"\d{1,3}(\.\d{3})+(,\d+)?", t):          # 1.534.759 / 1.440.000,000
        t = t.replace(".", "").replace(",", ".")
    else:
        t = t.replace(",", ".")
    try:
        return float(t)
    except ValueError:
        return None


# Registry numbers are kept only when the text prints them after a label (M.F / matricule fiscal / I.U / identifiant unique /
# code TVA / RC / registre de commerce). Round 2 (2026-11-08): models also copied the JORT reference of the notice
# ("2006G04090SANB1"), tax-office act numbers ("enregistré ... sous le n° 10811906") and took the RC when an MF was printed.
ID_LABEL = re.compile(r"(?<![A-Za-z])(?P<lab>M\.?\s?F\.?|matricule\s+fiscal[e]?|I\.?\s?U\.?|identifiant\s+unique|code\s+T\.?V\.?A\.?"
                      r"|registre\s+national\s+des\s+entreprises|R\.?N\.?E\.?|R\.?\s?C\.?|registre\s+(?:de|du)\s+commerce)(?![A-Za-z])"
                      r"[^\d\n]{0,90}?(?=[A-Z]\.?\d|\d)", re.I)       # "MF : N° 013751D", "registre de commerce ... sous le n°B1281997"
ID_TOKEN = re.compile(r"[0-9A-Z][0-9A-Z./\-]*")


def id_key(s) -> str:
    return re.sub(r"[^0-9A-Z]", "", str(s or "").upper())


def labelled_ids(text: str) -> list[tuple[str, str, int]]:
    """(kind MF | RC, value as printed, position) for every labelled registry number in the text."""
    out = []
    for m in ID_LABEL.finditer(text):
        lab = re.sub(r"[^a-z]", "", m.group("lab").lower())
        kind = "RC" if lab == "rc" or lab.startswith(("registrede", "registredu")) else "MF"
        rest, toks = text[m.end():m.end() + 40], []
        for t in re.split(r"( +)", rest.split("\n")[0]):          # tokens joined by single spaces: "18467 Z/A/M/000"
            if not t:
                continue
            if t.startswith(" "):
                if len(t) > 1 or not toks:
                    break
                continue
            tm = ID_TOKEN.match(t)
            if not tm or (toks and not (re.search(r"\d", tm.group(0)) or len(tm.group(0)) <= 3)):
                break
            toks.append(tm.group(0))
            if tm.end() < len(t):
                break
        val = " ".join(toks).strip(" .-/")
        if re.search(r"\d", val) and len(id_key(val)) >= 4:
            out.append((kind, val, m.start()))
    return out


def clean_id(value, text: str, ids: list | None = None):
    """The model's id -> the labelled number it matches (an RC replaced by the MF / IU printed next to it), else None."""
    k = id_key(value)
    if not k:
        return None
    ids = labelled_ids(text) if ids is None else ids
    hit = next((x for x in ids if id_key(x[1]) == k), None) or next(
        (x for x in ids if len(k) >= 5 and (id_key(x[1]).startswith(k) or k.startswith(id_key(x[1])))), None)
    if not hit:
        return None
    if hit[0] == "RC":                                       # same company's MF printed within 150 characters
        near = [x for x in ids if x[0] == "MF" and abs(x[2] - hit[2]) <= 150]
        if near:
            return min(near, key=lambda x: abs(x[2] - hit[2]))[1]
    return hit[1]


NUM_IN_TEXT = re.compile(r"(?<![\d,.])\d{1,3}(?:[ .  ]\d{3})+(?:,\d+)?(?![\d])|(?<![\d,.])\d+(?:,\d+)?(?![\d])")


def numbers_in(s: str) -> list[float]:
    """Numbers as printed in French: "2 500 000,000" = 2500000, "1.534.759" = 1534759, "37,92" = 37.92."""
    out = []
    for m in NUM_IN_TEXT.finditer(s or ""):
        v = num(m.group(0))
        if v is not None:
            out.append(v)
    return out


def near(v: float, vals: list[float]) -> bool:
    return any(abs(v - x) <= max(0.5, 0.002 * abs(x)) for x in vals)


def cells_found(quote: str, text: str) -> bool:
    """A table-row quote with columns left out ("AGRIMED | 7 572 200 | 37,92%"): every cell on ONE line of the text, in order."""
    cells = [fold(c) for c in quote.split("|") if fold(c)]
    if len(cells) < 2:
        return False
    for line in text.splitlines():
        lf, pos = fold(line), 0
        for c in cells:
            i = lf.find(c, pos)
            if i < 0:
                break
            pos = i + len(c)
        else:
            return True
    return False


def cells_near(quote: str, text: str) -> bool:
    """Reports: a table row printed over several lines (a label cell wrapped: "Intégration / globale", "Président du Conseil
    / d'Administration") or a number spaced otherwise ("49066" / "49 066"). The first cell (the row's name) must be on a
    line; the other cells within 2 lines of it: as printed, without spaces (numbers) or every word present. At least 70 %
    of the other cells and every number cell (pct, counts) must be there."""
    cells = [fold(c).lstrip("*-• ").strip() for c in quote.split("|")]
    cells = [c for c in cells if c]
    if len(cells) < 2 or len(cells[0]) < 2:
        return False
    lines = [fold(x) for x in text.splitlines()]
    for i, line in enumerate(lines):
        if cells[0] not in line:
            continue
        win = " ".join(lines[max(0, i - 2):i + 3])
        compact, words = re.sub(r"\s", "", win), set(re.findall(r"[a-z0-9]+", win))
        hits = 0
        for c in cells[1:]:
            ok = c in win or re.sub(r"\s", "", c) in compact or (
                re.search(r"[a-z]", c) and set(re.findall(r"[a-z0-9]+", c)) <= words)
            if not ok and re.fullmatch(r"[\d\s.,%-]+", c):
                break                                        # a number of the row that is not there: not this row
            hits += bool(ok)
        else:
            if hits >= max(1, 0.7 * (len(cells) - 1)):
                return True
    return False


def report_head(text: str) -> set:
    """Words naming the reporting company: the [document: X ...] line and the first lines of the document up to
    "siège social" (company name, its initials)."""
    lines = (text or "").splitlines()[:2]
    f = fold(" ".join(lines))
    m = re.search(r"siege social", f)
    return set(re.findall(r"[a-z0-9]+", f[:m.start()] if m else f[:400])) - {"document", "annual", "consolidated",
                                                                              "period", "pages", "first", "lines", "the", "of"}


# the reporting company PAYS: "achat de marchandises auprès de X", "frais ... encourus par A et dus à B" -> the other one
# is the supplier (smoke 2: CELLCOM / Hamila Distribution, ABC Tunisie / ABC BSC written the other way round)
PAYER = re.compile(r"\b(?:achats?|achete|acquis|frais|charges?|honoraires|redevances?|loyers?|souscrit|souscrite)\b[^.]{0,200}?"
                   r"(?:\baupres d|\bdus? a\b|\bdues? a\b|\bfactures? par\b|\bpayes? a\b|\bverses? a\b)")


# the reporting company asks / mandates another one: "l'UBCI a sollicité COMETE Engineering pour mener une mission"
PAYER2 = re.compile(r"\b(?:a sollicite|a confie a|a mandate|a fait appel a|a charge)\b")
# a holder written first: "SAH SA détient 99,999% des actions de sa filiale TRANSFLECHE" (the model wrote SAH subsidiary_of
# TRANSFLECHE, session 1); "X est une filiale de Y" is right as written
OWN_VERB = re.compile(r"\b(?:detient|detenait|possede|controle|sa filiale|ses filiales|participe au capital)\b")
# marks printed after a name in a table: footnote calls "(1)" "(*)", "(Achat)", "(HORS COTE)", "(ex …)"; "(Mère)" / "(société
# mère)" = the parent's own row of a scope table
NAME_MARK = re.compile(r"\s*(?:\((?:\d{1,2}|\*+|[a-z]|achats?|ventes?|hors[- ]cote|ex[- .][^)]*|soci[ée]t[ée] m[èe]re|m[èe]re"
                       r"|consolidante)\)|\*+)\s*$", re.I)
MERE = re.compile(r"\bmere\b|\bconsolidante\b")
REP_STOP = {"societe", "ste", "sa", "s", "a", "la", "le", "les", "de", "des", "du", "d", "l", "et", "the", "group", "groupe",
            "cie", "compagnie", "en", "au", "aux"}
# a guarantee given to a bank for another company's debt: "garantir le crédit … contracté par la société SGI", "engagé par sa
# filiale la société SAH Sénégal", "garante de la société « IAT »" -> object = that company, the bank = counterparty
DEBTOR = re.compile(r"(?:contract[ée]e?s?|engag[ée]e?s?|obtenue?s?)(?:\s+(?:en|au cours de(?: l['’]exercice)?)\s+\d{4})?\s+par\s+"
                    r"|(?:accord[ée]e?s?|octroy[ée]e?s?)\s+à\s+"
                    r"|garante?\s+(?:de|d['’])\s*|au profit de sa filiale\s+|en faveur de sa filiale\s+"
                    r"|cautions?(?: solidaires?)? en faveur (?:de|d['’])\s*(?=(?:sa |la |le |l['’])?(?:filiale|soci[ée]t[ée])|\s*(?:[«\"“]|,,)|(?:la |le |l['’])?(?-i:[A-Z]))"
                    r"|pour le compte (?:de|d['’])\s*(?=(?:sa |la |le |l['’])?(?:filiale|soci[ée]t[ée])|\s*(?:[«\"“]|,,)|(?:la |le |l['’])?(?-i:[A-Z]))"
                    r"|(?:couverture des |des )?engagements (?:de|d['’])\s*(?=(?:sa |la |le |l['’])?(?:filiale|soci[ée]t[ée])|\s*(?:[«\"“]|,,)|(?:la |le |l['’])?(?-i:[A-Z]))"
                    r"|(?:cr[ée]dits?|emprunts?|pr[êe]ts?)[^.|]{0,60}?au profit (?:de|d['’])\s*(?=(?:sa |la |l['’])?(?:filiale|soci[ée]t[ée]))"
                    r"|qui ont financ[ée] (?:les investissements |l['’]investissement )?(?:de |d['’])\s*"
                    r"|accorder (?:à|a|aux) (?:ses |sa |deux |les )*(?:filiales?\s+)",
                    re.I)
# ("octroyé par l'IFC à Attijari Bank": IFC lends, it is not the debtor)
PLEDGE = re.compile(r"nantissement|hypotheque|\bgage\b|delegation|cession de creances|garanties? reelles|garanties? hypothec|\baval\b|suretes?\b"
                    r"|les garanties suivantes|a consenti (?:a|aux) (?:l'ensemble des )?banques")
# a guarantee table row "UIB | Caution solidaire | ALMES | 8 150 000": the company after the guarantee cell is the debtor
STAFF = re.compile(r"\b(?:au|du) personnel\b|\baux (?:employes|salaries|agents)\b")
GUAR_CELL = re.compile(r"caution|aval|garantie|nantissement|hypoth", re.I)


def _debtor_name(quote: str) -> str:
    """The company whose debt is guaranteed, read after DEBTOR ("… par sa filiale la société SAH Sénégal d'un montant")."""
    for m in DEBTOR.finditer(quote):
        rest = re.sub(r"^\s*,,\s*", "", quote[m.end():])
        rest = re.sub(r"^(?:sa |ses |leur |la |l['’])?(?:filiale |soci[ée]t[ée] s[œo]eur )?(?:la |le |l['’])?(?:soci[ée]t[ée] )?",
                      "", rest, flags=re.I)
        rest = re.sub(r"^,,\s*", "", rest)                 # ",, TOUTALU ,," (SIAME prints ,, as quotes)
        n = re.match(r"[«\"“]?\s*([A-Z0-9][\w’'&.\-]*(?:\s+(?!d['’]un|d['’]une|pour|au|aux|en|de la|du|dans|et\b|à)"
                     r"[\w’'&.\-]+){0,5}?)\s*(?=\s*[«“]|,,|[»\"”,;.(]|\s+(?:d['’]un|d['’]une|pour|au|aux|en|dans|et|à)\b|$)", rest)
        if n and not re.match(r"(?:banque|la banque|soci[ée]t[ée])$", n.group(1), re.I):
            return n.group(1).strip(" .")
    cells = [c.strip() for c in quote.split("|")]
    for i, c in enumerate(cells[:-1]):
        if GUAR_CELL.search(c) and re.search(r"[A-Za-z]{2}", cells[i + 1]) and not numbers_in(cells[i + 1]):
            return cells[i + 1].strip(" .")
    return ""


def name_words(name: str) -> list:
    n = re.sub(r"[(«\[].*?[)»\]]", " ", fold(name or ""))
    ws = [w for w in re.findall(r"[a-z0-9]+", n) if w not in REP_STOP and len(w) >= 2]
    return ws or [w for w in [re.sub(r"\W", "", n) or re.sub(r"\W", "", fold(name or ""))] if w]   # "T.E.P (C.T.E.I)" -> tep


def cover(name: str, cell: str) -> float:
    """Share of a name's words in a table cell (1 when the whole name, or its letters without spaces, are there)."""
    f, ws = fold(name or "").strip(), name_words(name)
    if not ws or not cell:
        return 0.0
    if f in cell or re.sub(r"\W", "", f) in re.sub(r"\W", "", cell):
        return 1.0
    cw = set(re.findall(r"[a-z0-9]+", cell))
    return sum(w in cw for w in ws) / len(ws)


def head_words(text: str) -> set:
    """Words of the [document: …] line and the first lines up to "siège social" / "au capital" (the reporting company)."""
    f = fold(" ".join((text or "").splitlines()[:2]))
    m = re.search(r"siege social|\bau capital\b", f)
    return set(re.findall(r"[a-z0-9]+", f[:m.start()] if m else f[:400]))


def is_reporter(name: str, head: set) -> bool:
    ws = name_words(name)
    comp = re.sub(r"\W", "", fold(name or ""))
    return bool(ws) and (all(w in head for w in ws) or comp in head)


def row_label(quote: str) -> str:
    """The first cell of a table-row quote (folded, row number dropped), "" for a sentence."""
    if "|" in quote:
        cell = next((c for c in quote.split("|") if c.strip()), "")
    else:
        words = re.findall(r"[^\W\d]{2,}", quote)
        if len(re.findall(r"\d", quote)) < 4 or len(words) > 12:
            return ""
        m = re.match(r"\s*(?:\d{1,3}[\s_.)-]+)?(.*?)(?=\s+\d|$)", quote)
        cell = m.group(1) if m else ""
    return re.sub(r"^\s*(?:\d{1,3}[\s_.)-]+|[*•-]\s*)", "", fold(cell)).strip()


# a share count needs a count column or wording on the page ("Nbr d'actions", "nombre de titres", "quantité", "N bre")
COUNT_COLUMN = re.compile(r"\bnombre\b|\bnbre\b|\bn bre\b|\bnbr\b|\bnb\b|quantite|\bactions\b|\btitres detenus\b|\bparts sociales\b")


# a floor of a building let to a related company ("STRC 1 er étage", STB 2007): the company is the party
FLOOR = re.compile(r"\s+\d+\s*(?:er|ere|ère|eme|ème|e)\s*[ée]tage\s*$", re.I)
# reports: a fund's units held (SICAV BNA, FCPR Tuninvest Croissance) are not a company link (gold convention; funds have
# their own holdings tables); SICAF / SICAR are companies
FUND_NAME = re.compile(r"\b(?:sicav|fcp|fcpr|fcpcr|fcpvcr|fonds commun|placement obligataire|fonds n|fonds gere)\b")
# category rows of capital / portfolio tables ("SOCIETES ETRANGERES", "P ERSON N ES P HYSIQU ES", "Parts dans les
# Entreprises contrôlées"): tested on the name without spaces
CATEGORY = re.compile(r"^(?:societes|stes|personnes|institutionnels|investisseurs|etablissements|entreprises|organismes"
                      r"|banques|compagnies|actionnaires|residents|nonresidents)[a-z&.']*"
                      r"(?:etrangers|etrangeres|tunisiens|tunisiennes|nationales|nationaux|prives|privees|publics|publiques"
                      r"|physiques|morales|financiers|financieres|controlees|associees|coentreprises|divers|residents)$"
                      r"|^(?:partsdans|titresdeparticipation|participationsdans|soustotal|totaldes|totalgeneral"
                      r"|actionsdessocietes|autresactions|autrestitres)"
                      r"|^(?:tunisiens?|tunisiennes?|etrangers?|etrangeres?|nationaux|residents|nonresidents)$")
# "425.882 DT" in a report = 425 882 dinars (dot between thousands; the model read 425.882)
DOT_AMOUNT = re.compile(r"\b(\d{1,3}(?:\.\d{3})+)(?!,\d)\s*(?:dt|d|dinars?|tnd)\b")
# reports session 2 (2026-11-14): "37 KDT" / "70 mDT" kept as 37 / 70 -> x 1000; "139.912,500 Dinars" written 139 912 500
# (both separators dropped) -> the printed value
KDT_AMOUNT = re.compile(r"(?<![\d,.])(\d{1,3}(?:[ .  ]\d{3})+(?:,\d+)?|\d+(?:,\d+)?)\s*(?:k\s?dt|m\s?dt|k\s?tnd|kd|mille dinars"
                        r"|milliers de dinars)\b")
# borrowing written lender = borrower: "TAWASOL GROUP HOLDING a contracté un emprunt … auprès de la BNA", "crédits contractés
# par SUD RECOUVREMENT auprès d'ATTIJARI BANK", "STEQ a conclu avec BANK ZITOUNA un contrat de crédit"
BORROW = re.compile(r"\b(?:contract|obten|obtenu|benefici|conclu)\w*\b[^.]{0,160}?\baupres d")
# "conclu … avec" says nothing about who lends unless the other party is a bank ("STEQ a conclu avec BANK ZITOUNA un contrat
# de crédit"; not "UADH a conclu avec Economic Auto une convention de prêt", "la BFPME a conclu avec l'Etat")
BORROW_WITH = re.compile(r"\bconclu\w*\b[^.]{0,160}?\bavec\b")
BANK_NAME = re.compile(r"\b(?:banque|bank|biat|bna|stb|bh|ubci|uib|atb|attijari|amen bank|zitouna|btk|bte|bt|stusid|baraka|wifak|qnb"
                       r"|citibank|abc|tsb|btl|bfpme|bts|afd|bei|bird|ifc|sfi|bad|bers)\b")
LOAN_WORD = re.compile(r"\b(?:credits?|emprunts?|prets?|financements?|mourabha|ijara|leasing|billets de tresorerie|"
                       r"facilites?|decouvert)\b")
# bonds / commercial paper issued by A and subscribed by B: B lends to A ("émis par l'ATL et souscrits par l'ATB")
ISSUED_BY = re.compile(r"\bemis\w*\s+par\b[^.]{0,120}?\bsouscri\w*\s+par\b")
# a named person's pay in the quote of a board link ("La rémunération du Président … 78.000,000 Dinars")
PAY_WORD = re.compile(r"\b(?:remuneration|remunere|jetons de presence|salaires?|indemnites?|avantages en nature|appointements)\b")
# hand review of 320 links (2026-11-15, test4/checks/hand_review): report suppliers / creditors written the wrong way round
# 40 % of the time, board rows read as holdings, lawyers and blocked-account banks kept, bonds and generic banks as parties.
# Supplier by the verb: "SOMOCER a facturé … à SOTEMAIL", "la banque se charge d'accomplir …", "met à la disposition de" =
# the one BEFORE the verb supplies; "a confié à X", "paye à X", "contrat Takaful … avec X" = the one AFTER supplies
SUPPLY_BY = re.compile(r"\b(?:(?:a|ont|avait|avaient) (?:facture|vendu|livre|fourni|percu|realise)|facture (?:a|au|aux)\b|vend (?:a|au|aux)\b"
                       r"|fournit|percoit|se charge|assure (?:la|le|les|l')|assurera|(?:a |continue a )?mettre? a (?:la )?disposition"
                       r"|(?:a )?mis a (?:la )?disposition)")
SUPPLY_TO = re.compile(r"\b(?:(?:a )?confie(?:\s+en\s+\d{4})?\s+(?:a|au|aux)|a sollicite|a mandate|a fait appel a|fait appel a|paye a|a paye a|verse a|a verse a"
                       r"|(?:versees?|payees?|reglees?) a"
                       r"|contrats? (?:d'assurances?|takaful)[^.]{0,60}?\bavec|(?:a )?souscrit aupres d)")
SUPPLY_PASSIVE = re.compile(r"\b(?:factures?|fournis?|realises?|vendus?|livres?)\s+par\b")
# creditor by the wording: "créances détenues par A sur B", "A détient des créances … envers B" (B owes), "le solde du
# fournisseur X chez Y est créditeur" (X is owed)
CRED_ON = re.compile(r"creances?\b[^.]{0,80}?\b(?:envers|sur)\b")
CRED_SUPPLIER = re.compile(r"\bfournisseur\b[^.]{0,80}?\bcrediteur\b")
# a board table row read as a holding ("ASIRAK SA | Membre | M. Ridha ZERZERI | 2024 - 2026"): board words and no holding word
BOARD_ROW = re.compile(r"\b(?:administrateurs?|membre|president|lui[- ]meme|elle[- ]meme|represente(?:e)? par|mandats?|directeur general"
                       r"|premiers administrateurs)\b")
HOLD_WORD = re.compile(r"\bactions?\b|\bparts?\b|capital|%|detient|detenant|detenu|souscri|\bcede|cession|acqui|apport|actionnaire"
                       r"|associe|fondateur|participation|\btitres\b")
# lawyers of a suing bank ("Maître Jihed Barouni", "YOUNES HACHED AVOCAT"): the guide says nothing for them
LAWYER = re.compile(r"^(?:maitre|me)\b|\bavocats?\b")
# the bank of a blocked subscription account / of the subscribers' certificate: no business tie
BLOCKED = re.compile(r"comptes? indisponibles?|liste des souscripteurs|etat de versement|attestation de (?:depot|blocage)"
                     r"|certificat de (?:depot|blocage)")
SUBSCRIBED_AT = re.compile(r"souscriptions?\b[^.]{0,160}?\baupres d")   # "souscription … auprès de la Banque … (Agence …)"
# powers of signature / to carry out formalities given to a person: an internal mandate, not a tie between parties
DELEGATION = re.compile(r"\bdeleg\w*|pouvoirs? de signature|tous (?:les )?pouvoirs|donne(?:r)? pouvoir|confere(?:r)? (?:tous )?pouvoirs?")
# who owes in a receivables wording: "compte client Tuniphone", "Débiteurs parties liées (CVR, Nutritop)"
DEBTOR_ACCOUNT = re.compile(r"\b(?:compte |solde )?clients?\b|\bdebiteurs?\b")
# court officers of a rescue plan written as a related party
COURT_REL = re.compile(r"programme de sauvetage|commissaire a l'execution|\bsurveillant\b|administrateur judiciaire"
                       r"|mandataire judiciaire|liquidateur|juge commissaire|\bcurateurs?\b|\bmaitres\b")
# shareholders' current accounts: the shareholders lend to the company ("conventions de comptes courants actionnaires" with
# BINA HOLDING and Groupe STA, Carthage Cement), unless the company itself advances ("a avancé en compte courant associé")
SH_ACCOUNT = re.compile(r"comptes? courants? (?:d')?(?:des )?(?:actionnaires?|associes?)")
# deposits / premises written as a loan
DEPOSIT = re.compile(r"solde\w* des comptes|\bdepots?\b|compte courant crediteur|comptes? (?:a vue|d'epargne)")
LEASE_WORD = re.compile(r"\blocation\b|\bloyers?\b|\bbail\b")
# a bond named by its issuer and year ("MEUBLATEX 2015", "EL MOURADI SKANES BEACH 2003") as the guaranteed / financed party
BOND_YEAR = re.compile(r"\b(?:19|20)\d{2}(?:\s*[-/]\s*\d{1,2})?$")
BOND_QUOTE = re.compile(r"emprunt|obligat|tranche")
# a merger written for a purchase ("COMAR a procédé à l'acquisition … des bureaux … propriétés de PGI HOLDING")
MERGER_WORD = re.compile(r"fusion|absorb|absorption")


# holders that are not a party: the rest of the capital table, the market
GENERIC_PARTY = re.compile(r"^(?:le |les |la |un |une )?(?:public|divers|autres?(?: actionnaires| associes| porteurs)?|flottant"
                           r"|total|personnes? physiques?|actionnaires? divers|petits porteurs|fonds de commerce|societe"
                           r"|acquereur|cessionnaire|cedant|locataire|gerant|banques?|etablissements? bancaires?|sicar|sicaf"
                           r"|trois banques|des banques)$")
# table rows that are not a holder: unexercised rights, odd lots, own shares; a placeholder ("[Nom du Directeur Général]")
NON_PARTY = re.compile(r"^(?:droits? (?:non (?:convertis|exerces)|rompus|d'attribution|de souscription)|rompus|actions? propres"
                       r"|actions? auto-?detenues|auto-?detention|titres? auto-?detenus|\[)")
# a job title instead of a person's name ("président directeur général", "le liquidateur", "un administrateur",
# "Le Directeur Général de la BTE"): one "person" would sit on every board that has a CEO (session 4: BIAT-BT-BNA pairs)
ROLE_AS_NAME = re.compile(r"^(?:(?:le|la|les|l'|son|sa|leur|un|une|mr\.?|m\.)\s+)?(?:president|directeur|directrice|gerante?|co-?gerante?"
                          r"|administrat(?:eur|rice)|commissaire|liquidateur|mandataire|representant|membre|secretaire"
                          r"|tresorier|vice|pdg|dg)\b")
# market services named in offering / bond notices (broker collecting orders, registrar, depositary, liquidity contract):
# real but weak links -> kept, flagged, relation changed to related_party with role market_service (graph: own edge kind)
MARKET_SERVICE = re.compile(r"intermediaire en bourse|recueillir (?:sans frais )?les (?:ordres|souscriptions)|souscriptions .{0,60}"
                            r"(?:recues|reçues)|guichets|tenue du registre|teneur de registre|registre des (?:actionnaires|obligations)"
                            r"|depositaire|contrat de liquidite|charge de l'operation|placement global"
                            r"|agence de notation|a attribue.{0,80}\bnote\b|\bnotation\b")   # rating agency (Fitch North Africa)
# owner -> taker: "SOTUMAG a confié ... à Mr X", "X vend à Y"; the model sometimes puts the taker as subject
TRANSFER_VERB = re.compile(r"\b(?:a confie|confie|loue|donne(?:nt)? en (?:location|gerance)|vend(?:u|ent)?|cede(?:nt)?|a cede"
                           r"|consent(?:i)? une location)\b")


def name_pos(name: str, qf: str) -> int:
    """Position of a name in a folded quote: the whole name, else its longest word (>= 4 letters), else -1."""
    n = fold(name)
    i = qf.find(n) if n else -1
    if i >= 0:
        return i
    words = sorted((w for w in re.findall(r"[a-z0-9]{4,}", n)), key=len, reverse=True)
    return next((qf.find(w) for w in words if qf.find(w) >= 0), -1)
# who holds whom, read from the wording of an ownership quote (reports' notes): "BH INVEST dont le capital est détenu à 30 %
# par la BH BANK", "« LES SALINES » … détenu à 99,999% par la société mère ALKIMIA", "la société SOGEREC dans laquelle elle
# détient 99,97%", "S.N.M.V.T-MONOPRIX détient 98,73 % du capital de MONOGROS", "ses 2 filiales SICAV BNA", "CITY CARS GROS
# (filiale)", "BTE SICAR, filiale de la banque"
# a fund's own statement: the "Capital" note lists who holds the fund's units ("Amen Bank | 1 000 | 81,01%" in Phenicia Seed
# Fund's statement = Amen Bank holds 81 % of the fund), unlike its portfolio note (the fund holds the row)
FUND_CAPITAL = re.compile(r"montant du fonds|capital du fonds|nombre de parts|porteurs de parts|souscripteurs|repartition des parts"
                          r"|parts souscrites")
FUND_PORTFOLIO = re.compile(r"portefeuille|titres de participation|participations|actions et parts|emplois en|etat des titres")
FUND_REPORTER = {"fund", "fonds", "fcpr", "fcp", "fcpcr", "fcpvcr"}
SCOPE_MARK = re.compile(r"\b(?:ig|me|mee|ip|i\.g|m\.e|integration globale|mise en equivalence|integration proportionnelle"
                        r"|filiale|associee|entreprise associee|coentreprise|methode)\b")
HELD_BY = re.compile(r"\bdetenu(?:e|es|s)?\b[^.;]{0,90}?\bpar\b")
WHERE_HOLDS = re.compile(r"\b(?:dans laquelle|dans lequel|dont)\s+(?:elle|il|la banque|la societe|le groupe|nous|on)\s+"
                         r"(?:detient|detenait|possede)\b")
HOLDS_CAPITAL = re.compile(r"\b(?:detient|detenait|possede)\b[^.;]{0,60}?\b(?:du|dans le|au) capital (?:de|du|d)\b")
OWN_SUB = re.compile(r"\b(?:sa|ses|leurs?)\s+(?:\d+\s+|deux\s+|trois\s+)?filiales?\b")
SUB_OF = re.compile(r"[,(]\s*(?:sa\s+|une\s+)?filiale(?:\s+(?:de|du|d)\b|\s*\))")


FILIALE_DE = re.compile(r"\b(?:est|etant|sont|devenue?)\s+(?:une\s+|la\s+|des\s+)?filiales?\s+(?:de|du|d)\b")
LEAD_WORDS = {"la", "le", "l", "les", "de", "du", "d", "des", "societe", "ste", "mere", "au", "aux", "the", "sa"}
TRAIL_WORDS = {"sa", "s", "a", "sarl", "suarl", "plc", "spa"}


def _words(s: str) -> list:
    return re.findall(r"[a-z0-9]+", s)


def reporter_loose(name: str, head: set) -> bool:
    """is_reporter, generic words left out ("STB BANK" on a page headed "STB", "Groupe Amen Bank")."""
    ws = set(name_words(name)) - {"bank", "banque", "group", "groupe", "holding"}
    return is_reporter(name, head) or (bool(ws) and ws <= head)


def scope_lead(quote: str) -> str:
    """A scope row printed without enough numbers for row_label ("ARTEGROS 100% Contrôle exclusif"): the text before the
    first number, when the quote carries a consolidation word."""
    qf = fold(quote)
    if "%" not in quote or not SCOPE_MARK.search(qf) or len(qf.split()) > 14:
        return ""
    lead = re.split(r"\s\d|\|", qf, maxsplit=1)[0].strip()
    return "" if len(lead.split()) > 6 or re.search(r"\b(?:detient|est|sont|a|par|de sa|ses)\b", lead) else lead


SECTION_CAPITAL = re.compile(r"repartition du capital|structure de l.actionnariat|actionnariat|capital social (?:est )?reparti"
                             r"|liste des actionnaires|principaux actionnaires")
SECTION_PART = re.compile(r"\b\d+\s*[.)-]\s*(?:\d+\s*[.)-]?\s*)?(?:les\s+)?participations?\b(?!\s+(?:au|du|des|de|aux)\b)"
                          r"|assure le controle|tableau des (?:filiales|participations)|liste des (?:filiales|participations)"
                          r"|titres de participation|filiales et participations|perimetre de consolidation")


def section_kind(text_folded: str, cell: str) -> str:
    """'capital' / 'participations': the nearest heading wording in the 1,500 characters above the row on the page."""
    i = text_folded.find(cell) if cell else -1
    if i <= 0:
        return ""
    back = text_folded[max(0, i - 1500):i]
    c = max((m.start() for m in SECTION_CAPITAL.finditer(back)), default=-1)
    p = max((m.start() for m in SECTION_PART.finditer(back)), default=-1)
    return "" if c == p == -1 else "capital" if c > p else "participations"


def holder_by_wording(qf: str, subj: str, obj: str) -> str:
    """'subject' / 'object' = the side the wording names as the holder, '' when the quote does not say. The reporting company
    can be left implicit ("dans laquelle elle détient"): one named side is enough. A name must close the text before the
    phrase / open the text after it word for word (not just share words: "Tunisie Leasing à Tunisie LLD")."""
    sides = (("subject", subj), ("object", obj))
    other = lambda side: "object" if side == "subject" else "subject"
    if re.search(r"\belle[\s-]meme\b|\breciproque|\bcroisee?s?\b", qf):
        return ""                                    # "… sa filiale X détenant elle-même 0,833 % de la société mère"

    def pick(found):                                 # several names fit ("BTE" / "BTE SICAR"): the longer one
        return max(found, key=lambda sn: len(name_words(sn[1])))[0] if len(found) == 1 or \
            len({len(name_words(n)) for _, n in found}) > 1 else ""

    def ends(s):                                     # sides whose name closes s
        w = _words(s[-300:])
        while w and w[-1] in TRAIL_WORDS:
            w.pop()
        return [(sd, n) for sd, n in sides if (nw := name_words(n)) and w and w[-1] == nw[-1]
                and set(nw) <= set(w[-(len(nw) + 3):])]

    def starts(s, whole=False):                      # sides whose name opens s ("la société mère ALKIMIA S.A")
        w = _words(s[:300])
        while w and w[0] in LEAD_WORDS:
            w.pop(0)
        out = []
        for sd, n in sides:
            nw = name_words(n)
            if not nw or not w or w[0] != nw[0] or not set(nw) <= set(w[:len(nw) + 3]):
                continue
            if whole:                                # a list item: the name must end the item ("Land'Or" ≠ "Land'Or Foods")
                k = max(w.index(x) for x in nw if x in w[:len(nw) + 3]) + 1
                if k < len(w) and w[k] not in TRAIL_WORDS | {"et"} and not re.match(
                        r"[^a-z0-9]*?(?:\b(?:s\.?a\.?|sarl)\b)?\s*[,;.(«»)\"]", _after_words(s, k)):
                    continue
            out.append((sd, n))
        return out
    m = HELD_BY.search(qf)
    if m and starts(qf[m.end():]):                   # "… détenu à X% par <holder>"
        return pick(starts(qf[m.end():]))
    m = FILIALE_DE.search(qf)
    if m:                                            # "MLA est une filiale de <holder>, dans laquelle elle détient …"
        if starts(qf[m.end():]):
            return pick(starts(qf[m.end():]))
        if ends(qf[:m.start()]):
            h = pick(ends(qf[:m.start()]))
            return other(h) if h else ""
    m = SUB_OF.search(qf)
    if m and ends(qf[:m.start()]):                   # "<held>, filiale de …" / "<held> (filiale)"
        h = pick(ends(qf[:m.start()]))
        return other(h) if h else ""
    m = WHERE_HOLDS.search(qf)
    if m and ends(qf[:m.start()]):                   # "<held>, dans laquelle elle détient"
        h = pick(ends(qf[:m.start()]))
        return other(h) if h else ""
    m = HOLDS_CAPITAL.search(qf)
    if m and starts(qf[m.end():]):                   # "<holder> détient … du capital de <held>"
        held = pick(starts(qf[m.end():]))
        if held and name_pos(dict(sides)[other(held)], qf[:m.start()]) >= 0:
            return other(held)
    m = OWN_SUB.search(qf)
    if m and starts(qf[m.end():], whole=True) and not re.search(r"\b(?:par|via|travers|respectivement)\b", qf[max(0, m.start() - 25):m.start()]):
        held = pick(starts(qf[m.end():], whole=True))   # "<holder> est le dépositaire de ses 2 filiales <held>": the owner
        if held:                                        # is named just before (not "… et de sa filiale « CAR GROS »")
            hp = name_pos(dict(sides)[other(held)], qf[:m.start()])
            if hp >= 0 and m.start() - hp - len(fold(dict(sides)[other(held)])) <= 40:
                return other(held)
    return ""


def _after_words(s: str, k: int) -> str:
    """The text of s after its first k words."""
    it = list(re.finditer(r"[a-z0-9]+", s))
    return s[it[k - 1].end():] if 0 < k <= len(it) else ""


HEAD_GENERIC = {"societe", "compagnie", "intermediaire", "bourse", "groupe", "tunisie", "tunisienne", "banque", "capital"}


def in_head(name: str, head: set) -> bool:
    """Every distinctive word (>= 3 letters, bracketed parts and generic words left out) of a name is in the head words."""
    n = re.sub(r"[(«\[].*?[)»\]]", " ", fold(name))
    words = [w for w in re.findall(r"[a-z0-9]{3,}", n) if w not in HEAD_GENERIC and w not in ("des", "les", "pour", "and")]
    return bool(words) and all(w in head for w in words)
# market infrastructure: a depository / regulator named in a notice is not a business link (a smoke run item gave "Tunisie
# Clearing related_party ALKIMIA" from "actions prises en charge par Tunisie Clearing")
# collective holders written as a party ("Messieurs les actionnaires de X", "les créanciers de la société", "Placement privé")
COLLECTIVE = re.compile(r"^(?:messieurs |mesdames |mm\.? )?(?:les |des |aux |tous les )?(?:actionnaires|associes|creanciers"
                        r"|souscripteurs|porteurs|obligataires)\b|^placement prive\b|^actions? non deposees?\b")
# associations, unions, GDA, clubs, building syndics, curator boards: the guide says nothing for them (session 5 kept
# "Amicale des fonctionnaires de la Banque de Tunisie", "Association des retraités de l'UIB" as boards)
ASSOCIATION = re.compile(r"^(?:l'|l |la |le |une? )?(?:association|amicale|club|ligue|federation|union (?:regionale|locale|nationale)"
                         r"|groupement de developpement|gda\b|syndic\b|bureau de syndic|syndicat|commission de curateurs"
                         r"|parti\b|jeunesse|esperance sportive|etoile sportive|club sportif)")
ASSOC_QUOTE = re.compile(r"\bassociation\b|\bamicale\b|groupement de developpement agricole|\bgda\b|\bclub\b|\bsyndic\b")
# an asset written as a party: "Immeuble à vendre", "titre foncier n° 22760", "fonds de commerce exploité à …"
PROPERTY = re.compile(r"^(?:l'|le |la |les |un |une |la totalite de l'?\s?)?(?:immeuble|titre foncier|terrain|appartement|villa"
                      r"|parcelle|lot\b|propriete|local\b|locaux|fonds de commerce|bien\b|biens\b|depot\b|hangar|usine sise"
                      r"|chalutier|navire|bateau|vehicule|camion|voiture)")
PROPERTY_ANY = re.compile(r"\btf\s*n|titre foncier|\bindivises?\b")       # "71ème indivises du TF n° 59786 Tunis"
# a bond loan written as the party ("BNA guarantor_of emprunt obligataire «AIL 2005»"): the issuer is the company in the
# notice head (first name line: "Arab International Lease")
BOND = re.compile(r"^(?:l'|un |une |le |les )?(?:emprunts? obligataires?|obligataires?|emprunt)\b")
HEAD_SKIP = re.compile(r"^(?:\[debut de la notice\]|#*\s*notice|avis|convocation|communique|annonce|augmentation|emission|offre|"
                       r"assemblee|extrait|\W*$)")
CAUTION = re.compile(r"\bcaution\b|\bsaisie?\b|debitrice|debiteur")


def head_issuer(text: str) -> str:
    """First name line of the notice head (before "au capital" / "siège social")."""
    for line in (text or "")[:1500].splitlines():
        f = fold(line).strip(" #*|-")
        if re.search(r"\bau capital\b|siege social", f):
            break
        if f and not HEAD_SKIP.match(f) and len(f) > 3:
            return line.strip(" #*|-\"«»")
    return ""


INFRA = re.compile(r"tunisie clearing|sticodevam|conseil du marche financier|^cmf$|bourse des valeurs mobilieres|^bvmt$")
HONORIFIC = re.compile(r"^(?:(?:mr|mrs|m|mme|mlle|melle|madame|monsieur|mademoiselle|messieurs|mesdames|sieur|dame|feu|dr|docteur)"
                       r"(?:\.\s*|\s+))+", re.I)                         # "Mr.Lotfi ABDENNADHER", "M. Hédi"


def check(rel: dict, text_folded: str, text: str = "", ids: list | None = None, report: bool = False,
          period: str | None = None, topics: list | None = None) -> dict:
    """Normalise one relation and add check flags. Never raises."""
    r = {k: rel.get(k) for k in SCHEMA["properties"]["relations"]["items"]["properties"]}
    flags = []

    def swap_sides(flag="direction_swapped"):
        for a in ("", "_kind", "_id"):
            r[f"subject{a}"], r[f"object{a}"] = r.get(f"object{a}"), r.get(f"subject{a}")
        flags.append(flag)
    for k, allowed in (("relation", RELATIONS), ("action", ACTIONS), ("subject_kind", KINDS), ("object_kind", KINDS)):
        if r.get(k) not in allowed:
            flags.append(f"bad_{k}")
    for k in ("pct", "shares", "amount_tnd"):
        r[k] = num(r.get(k))
    if r["pct"] is not None and not (0 < r["pct"] <= 100):
        flags.append("pct_out_of_range")
    if r.get("date") and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(r["date"])):
        if report:                                   # reports: the period end is filled in below; not a reason to drop
            r["date"] = None
            flags.append("date_dropped")
        else:
            flags.append("bad_date")
    for side in ("subject", "object"):                       # persons: name only
        if r.get(f"{side}_kind") == "person":
            r[f"{side}_id"] = None
        elif text and r.get(f"{side}_id"):
            before = r[f"{side}_id"]
            r[f"{side}_id"] = clean_id(before, text, ids)
            if r[f"{side}_id"] != before:
                flags.append(f"{side}_id_fixed" if r[f"{side}_id"] else f"{side}_id_dropped")
        if r.get(side):
            r[side] = CIN.sub("", str(r[side])).strip(" ,;")
            if r.get(f"{side}_kind") == "person":
                r[side] = HONORIFIC.sub("", r[side]).strip() or r[side]
    quote = r.get("quote") or ""
    if not found(quote, text_folded):
        if "|" in quote and text and cells_found(quote, text):
            flags.append("quote_cells_found")
        elif report and "|" in quote and text and cells_near(quote, text):
            flags.append("quote_cells_near")
        else:
            flags.append("quote_not_found")
    # numbers: "2 500 000,000" read as 2.5 billion (comma ignored) -> the value printed in the quote / 1000
    qnums = numbers_in(quote)
    for k in ("shares", "amount_tnd"):
        v = r.get(k)
        if v is None or not qnums or near(v, qnums):
            continue
        if report and k == "amount_tnd":
            continue                               # reports: amounts checked in the report block below
        if near(v / 1000, qnums) and not report:   # reports: "1 969 KDT" -> 1 969 000 is right
            r[k] = v / 1000
            flags.append(f"{k}_scaled")
        elif not near(v, numbers_in(text)):
            flags.append(f"{k}_not_in_text")
    if r.get("counterparty") and r.get("object") and fold(r["counterparty"]) == fold(r["object"]):
        r["counterparty"] = None                               # a subscriber "bought from" the issuer itself
        flags.append("counterparty_is_object")
    qf = fold(quote)
    if r.get("relation") in ("business_leased_to", "business_sold_to") and r.get("subject") and r.get("object"):
        v = TRANSFER_VERB.search(qf)
        ps, po = name_pos(r["subject"], qf), name_pos(r["object"], qf)
        if v and 0 <= po < v.start() < ps:                    # object named before the verb, subject after: reversed
            for a in ("", "_kind", "_id"):
                r[f"subject{a}"], r[f"object{a}"] = r.get(f"object{a}"), r.get(f"subject{a}")
            flags.append("direction_swapped")
    if r["pct"] is not None and not (0 < r["pct"] <= 100):
        r["pct"] = None
    if report:
        for side in ("subject", "object"):
            if r.get(side) and FLOOR.search(r[side]):
                r[side] = FLOOR.sub("", r[side]).strip()
                flags.append(f"{side}_floor_dropped")
        # premises let / sold between related companies are an agreement, not a business (fonds de commerce) transfer
        if r.get("relation") in ("business_leased_to", "business_sold_to") and "fonds de commerce" not in qf:
            r["role"] = r.get("role") if r.get("role") not in (None, "", "location", "cession") else (
                "location" if r["relation"] == "business_leased_to" else "cession")
            r["relation"] = "related_party"
            flags.append("premises_to_related_party")
        if r.get("relation") == "shareholder_of" and FUND_NAME.search(fold(r.get("object") or "")):
            flags.append("fund_units")
        if r.get("amount_tnd") is not None:
            if r["amount_tnd"] == 0:
                r["amount_tnd"] = None                    # "l'encours ... est nul"
            else:
                fixed = False
                for m in DOT_AMOUNT.finditer(qf):
                    v = float(m.group(1).replace(".", ""))
                    if abs(r["amount_tnd"] * 1000 - v) <= 1:
                        r["amount_tnd"] = v
                        flags.append("amount_tnd_dot_thousands")
                        fixed = True
                        break
                if not fixed:                      # "139.912,500" written 139912500: separators dropped
                    for m in NUM_IN_TEXT.finditer(qf):
                        v, digits = num(m.group(0)), re.sub(r"\D", "", m.group(0))
                        if v is not None and re.search(r"\d[ .\u00a0\u202f]\d{3}.*,", m.group(0)) and digits and abs(r["amount_tnd"] - int(digits)) <= 1 \
                                and abs(v - r["amount_tnd"]) > 1:
                            r["amount_tnd"] = v
                            flags.append("amount_tnd_separators")
                            fixed = True
                            break
                if not fixed:                      # "37 KDT" kept as 37
                    for m in KDT_AMOUNT.finditer(qf):
                        v = num(m.group(1))
                        if v is not None and near(r["amount_tnd"], [v]):
                            r["amount_tnd"] = round(v * 1000, 3)
                            flags.append("amount_tnd_kdt")
                            fixed = True
                            break
                v = r["amount_tnd"]
                if not fixed and not near(v, qnums) and not near(v / 1000, qnums):
                    tn = numbers_in(text)
                    if not near(v, tn) and not near(v / 1000, tn):
                        r["amount_tnd"] = None     # a number that is nowhere on the page (SOGEREC "11 000 000")
                        flags.append("amount_tnd_dropped")
        mere = False
        for side in ("subject", "object"):
            while r.get(side) and NAME_MARK.search(r[side]):
                mere = mere or (side == "subject" and bool(re.search(r"m[èe]re|consolidante", NAME_MARK.search(r[side]).group(0),
                                                                     re.I)))   # "STB BANK (société Mère)" as object = the parent
                r[side] = NAME_MARK.sub("", r[side]).strip()
                if f"{side}_mark_dropped" not in flags:
                    flags.append(f"{side}_mark_dropped")
        rh, hw = report_head(text), head_words(text)

        def swap():
            for a in ("", "_kind", "_id"):
                r[f"subject{a}"], r[f"object{a}"] = r.get(f"object{a}"), r.get(f"subject{a}")
            flags.append("direction_swapped")
        if r.get("relation") == "subsidiary_of" and r.get("subject") and r.get("object"):
            cell = row_label(quote) or (scope_lead(quote) if "consolidation" in set(topics or []) else "")
            if fold(r["subject"]).strip() == fold(r["object"]).strip() or (mere and cell):
                flags.append("self_scope_row")       # "Arab Tunisian Bank | Financier | Mère | Intégration globale"
            elif cell:
                sc, oc = cover(r["subject"], cell), cover(r["object"], cell)
                if sc == oc == 1:                    # "BTE" and "BTE – SICAR" both in "BTE – SICAR": the longer name is the row
                    sc, oc = len(name_words(r["subject"])), len(name_words(r["object"]))
                row_side = "object" if oc > sc else "subject" if sc > 0 else ""
                other = "subject" if row_side == "object" else "object"
                if row_side and hw and is_reporter(r["subject"], hw) and is_reporter(r["object"], hw):
                    flags.append("self_scope_row")   # both names are the reporting company's ("Banque de Tunisie" row, cut
                                                     # from "Banque de Tunisie et des Emirats", BTE 2011)
                elif row_side and hw and is_reporter(r[row_side], hw) and not is_reporter(r[other], hw):
                    # the row is the reporting company's own: a parent column names the entity ("CEREALIS | INTER
                    # DISTRIBUTION | 99,80%") -> entity subsidiary_of reporter; else the parent's own row paired with
                    # another entity ("BIAT | 100,00", "Amen Bank | mère | IG", "SIMPAR | 100,00%") -> dropped
                    rest = fold("|".join(quote.split("|")[1:])) if "|" in quote else ""
                    if rest and not MERE.search(qf) and cover(r[other], rest) >= 0.99:
                        if row_side == "subject":
                            swap()
                    else:
                        flags.append("self_scope_row")
                elif row_side == "object":           # the row names the object: it is the entity ("BTE subsidiary_of T.E.P",
                    swap()                           # "AMEN BANK subsidiary_of AMEN IMMOBILIERE" from that company's row)
            else:
                v = OWN_VERB.search(qf)
                ps, po = name_pos(r["subject"], qf), name_pos(r["object"], qf)
                if v and 0 <= ps < v.start() < po and not re.search(r"\bfiliale (?:de|du|d)\b", qf[ps:po]):
                    swap()                           # "SAH SA détient 99,999% … de sa filiale TRANSFLECHE"
        tops = set(topics or [])
        if r.get("relation") == "shareholder_of" and r.get("subject") and r.get("object") and hw and (
                ("capital" in tops) != ("participations" in tops)):
            cell = row_label(quote)
            sc, oc = cover(r["subject"], cell), cover(r["object"], cell)
            if sc == oc == 1:                        # "SFBT DIST" row: "SFBT DIST" and "SFBT" both in it -> the longer name
                sc, oc = len(name_words(r["subject"])), len(name_words(r["object"]))
            rep_s, rep_o = is_reporter(r["subject"], hw), is_reporter(r["object"], hw)
            sec = section_kind(text_folded, cell)    # the heading above the row beats the page topic ("2. PARTICIPATION …
            cap_page = sec == "capital" or (not sec and "capital" in tops)   # dont ASSURANCES MAGHREBIA assure le contrôle"
            part_page = sec == "participations" or (not sec and "participations" in tops)   # on a page tagged capital)
            if cell and (cap_page and rep_s and not rep_o and oc > sc                 # capital table: the row = a holder
                         or part_page and rep_o and not rep_s and sc > oc):          # holdings: the row = held company
                swap()                               # "CARTHAGE CEMENT shareholder_of BINA CORP" from its own capital table
        if (r.get("relation") == "shareholder_of" and r.get("subject") and r.get("object") and hw and FUND_REPORTER & hw
                and is_reporter(r["subject"], hw) and not is_reporter(r["object"], hw)):
            cell = row_label(quote)
            i = text_folded.find(cell) if cell and cover(r["object"], cell) >= 1 else -1
            if i > 0:
                back = text_folded[max(0, i - 1500):i]
                cap = max((m.start() for m in FUND_CAPITAL.finditer(back)), default=-1)
                port = max((m.start() for m in FUND_PORTFOLIO.finditer(back)), default=-1)
                if cap > port:
                    swap()                           # the row holds units of the fund; its % column is the share of the
                    flags.append("fund_unitholder_row")   # nominal value repaid (78,20 % on every row), not a stake
                    r["pct"] = None
        if (r.get("relation") == "shareholder_of" and r.get("subject") and r.get("object") and hw and "consolidation" in tops
                and "capital" not in tops and reporter_loose(r["object"], hw) and not is_reporter(r["subject"], hw)):
            cell = row_label(quote) or scope_lead(quote)
            if cell and reporter_loose(r["subject"], hw) and SCOPE_MARK.search(qf):
                flags.append("self_scope_row")       # "Banque de l'Habitat (société mère) | 99,78% | IG" against the group
            elif (cell and cover(r["subject"], cell) >= cover(r["object"], cell) and SCOPE_MARK.search(qf)
                    and r.get("subject_kind") != "person"):
                swap()                               # a scope row is a company the group holds ("TFB | 49,99% | MEE", STB);
                flags.append("scope_row_held")       # not the reporter's own capital table on the same page
        if r.get("relation") in ("shareholder_of", "subsidiary_of") and r.get("subject") and r.get("object") \
                and "scope_row_held" not in flags:
            h = holder_by_wording(qf, r["subject"], r["object"])
            cur = "subject" if r["relation"] == "shareholder_of" else "object"
            if h and h != cur:
                swap()                               # "BH INVEST dont le capital est détenu à 30% par la BH BANK"
                flags.append("holder_by_wording")
        pm = PAYER.search(qf) if r.get("relation") == "supplier_of" else None
        pm2 = PAYER2.search(qf) if r.get("relation") == "supplier_of" else None
        if rh and r.get("subject") and r.get("object") and in_head(r["subject"], rh) and not in_head(r["object"], rh) and (
                (pm and name_pos(r["object"], qf) > pm.start())
                or (pm2 and fold(r["object"]) in qf[pm2.end():pm2.end() + 120])):
            swap()                                   # the reporting company buys / asks: the other one is the supplier
        if (r.get("relation") == "lender_to" and r.get("subject") and SH_ACCOUNT.search(qf) and not re.search(r"\bavanc", qf)
                and hw and is_reporter(r["subject"], hw) and not is_reporter(r.get("object") or "", hw)):
            swap()                                   # the shareholders lend through their current accounts
            flags.append("shareholder_current_account")
        if r.get("relation") == "supplier_of" and re.search(r"dividende", qf + " " + fold(r.get("role") or "")):
            r["relation"], r["role"] = "related_party", "dividendes"   # dividends paid to a shareholder (Amen Bank / COMAR)
            flags.append("dividend_not_supply")
        if (r.get("relation") == "guarantor_of" and r.get("object_kind") == "bank" and r.get("counterparty")
                and not BANK_NAME.search(fold(r["counterparty"])) and fold(r["counterparty"]) in qf):
            r["object"], r["counterparty"] = r["counterparty"], r["object"]   # the debtor written as counterparty ("SIAME
            r["object_kind"], r["object_id"] = "company", None                # caution … AMEN BANK pour le compte de CONTACT")
            flags.append("guarantee_debtor_from_counterparty")
        if r.get("relation") == "guarantor_of" and STAFF.search(qf):
            flags.append("private_obligation")   # loans of the staff guaranteed by the company (TUNISAIR / AMEN BANK CEA)
        bank_obj = r.get("object_kind") == "bank" or bool(BANK_NAME.search(fold(r.get("object") or "")))
        if r.get("relation") == "guarantor_of" and bank_obj and r.get("subject"):
            debtor = _debtor_name(quote)
            if debtor and cover(debtor, fold(r["object"])) < 0.5 and cover(debtor, fold(r["subject"])) < 1:
                r["counterparty"] = r["object"]      # "SOTUVER caution au profit de la BT … crédit contracté par SGI"
                r["object"], r["object_kind"], r["object_id"] = debtor, "company", None
                flags.append("guarantee_debtor_from_quote")
            elif not debtor and PLEDGE.search(qf) and not re.search(r"\bcaution", qf) and hw and is_reporter(r["subject"], hw):
                swap()                               # "ADWYA: nantissement … au profit de la banque ATTIJARI BANK" = the
                r["relation"] = "lender_to"          # pledge of the company's own loan
                r["role"] = r.get("role") or "prêt garanti"
                flags.append("pledge_to_lender")
            elif not debtor and hw and not is_reporter(r["subject"], hw) and not is_reporter(r["object"], hw):
                rep = re.match(r"\[document:\s*([^|\]]+)", text or "")
                if rep and rep.group(1).strip():     # a third party guarantees the reporting company's loan from the bank
                    r["counterparty"] = r["object"]  # ("Caution solidaire de la société Partner Investment" for PGH's
                    r["object"], r["object_kind"], r["object_id"] = rep.group(1).strip(), "company", None   # UBCI loan)
                    flags.append("guarantee_debtor_reporter")
        if r.get("relation") == "lender_to" and r.get("subject") and r.get("object") and "pledge_to_lender" not in flags:
            ps, po = name_pos(r["subject"], qf), name_pos(r["object"], qf)
            if ps < 0 and hw and is_reporter(r["subject"], hw):
                m0 = re.search(r"\b(?:la|votre) societe\b", qf)
                ps = m0.start() if m0 else -1        # "La société a contracté … auprès de la BH EQUITY" (= the reporter)
            b, e = BORROW.search(qf), ISSUED_BY.search(qf)
            if not b and (r.get("object_kind") == "bank" or BANK_NAME.search(fold(r["object"]))) and not BANK_NAME.search(
                    fold(r["subject"])):
                b = BORROW_WITH.search(qf)
            if b and LOAN_WORD.search(qf) and 0 <= ps < b.end() <= po:
                swap()                               # the subject borrowed from the object
                flags.append("borrower_to_lender")
            elif e and e.start() <= ps < e.start() + e.group(0).rfind("souscri") <= po:
                swap()                               # issued by the subject, subscribed by the object
                flags.append("issuer_to_subscriber")
        if report and "person" in (r.get("subject_kind"), r.get("object_kind")) and PAY_WORD.search(qf) and r.get(
                "relation") == "director_of":
            flags.append("person_payment")           # the quote states a named person's pay
        if r.get("shares") is not None and not COUNT_COLUMN.search(text_folded):
            r["shares"] = None                       # no share-count column on the page: the number was a value (BNA 2016)
            flags.append("shares_no_count_column")
        if not r.get("date") and period and re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(period)):
            r["date"] = period
            flags.append("date_from_period")
    hw0 = head_words(text) if report and text else set()

    def pos(name, other=""):                         # exact name first, else its longest word (not inside the other
        f = fold(name or "")                         # side's name: "Zitouna" in "Zitouna Takaful"); the reporting company
        i = qf.find(f) if f else -1                  # not named in a report quote = the implicit subject ("La conclusion
        if i < 0:                                    # d'un contrat … avec Zitouna Takaful")
            i = name_pos(name or "", qf)
            fo = fold(other or "")
            j = qf.find(fo) if fo else -1
            if i >= 0 and j >= 0 and j <= i < j + len(fo):
                i = -1
        if i < 0 and hw0 and is_reporter(name or "", hw0):
            i = -0.5
        return i

    def who(m, after: bool):
        """The side named right after (after=True) or right before the match m, when the other side is on the other side."""
        if not (r.get("subject") and r.get("object")):
            return ""
        ps, po = pos(r["subject"], r["object"]), pos(r["object"], r["subject"])
        if ps == po or (ps < 0 and ps != -0.5) or (po < 0 and po != -0.5):
            return ""
        sides = {"subject": ps, "object": po}
        aft = {k: v for k, v in sides.items() if v >= m.end()}
        bef = {k: v for k, v in sides.items() if v < m.start()}
        if len(aft) == 1 and len(bef) == 1:
            return (min(aft, key=aft.get) if after else max(bef, key=bef.get))
        return ""
    if r.get("relation") == "supplier_of":
        sup = ""
        for rx, after in ((SUPPLY_TO, True), (SUPPLY_PASSIVE, True), (SUPPLY_BY, False)):
            m = rx.search(qf)
            if m:
                sup = who(m, after)
                if sup:
                    break
        if sup == "object":
            swap_sides()
            flags.append("supplier_by_verb")
    if r.get("relation") == "creditor_of" and r.get("subject") and r.get("object"):
        ps, po = pos(r["subject"], r["object"]), pos(r["object"], r["subject"])
        m = CRED_ON.search(qf)
        debtor = ""
        if m and ps != po and min(ps, po) != -1:     # the side named after "envers / sur" owes ("créances détenues par
            aft = [k for k, v in (("subject", ps), ("object", po)) if v >= m.end()]   # Carthage Cement sur BINA TRADE")
            debtor = aft[0] if len(aft) == 1 else ""
        if debtor == "subject":
            swap_sides()
            flags.append("creditor_by_wording")
        if not debtor:
            m = DEBTOR_ACCOUNT.search(qf)        # "le compte client Tuniphone", "Débiteurs parties liées (CVR, Nutritop)"
            if m:
                w = qf[m.end():m.end() + 45]
                hits = [k for k in ("subject", "object") if any(x in w for x in re.findall(r"[a-z0-9]{4,}", fold(r[k]))
                                                                if x not in HEAD_GENERIC)]
                if hits == ["subject"]:
                    swap_sides()
                    flags.append("creditor_by_wording")
                    debtor = "object"
        if not debtor:
            m = CRED_SUPPLIER.search(qf)
            if m:                                    # "le solde du fournisseur SOGEST chez la SIMPAR est créditeur": the
                w = qf[m.start() + len("fournisseur"):m.start() + len("fournisseur") + 45].split(" chez ")[0]  # supplier is owed
                hits = [k for k in ("subject", "object") if any(x in w for x in re.findall(r"[a-z0-9]{4,}", fold(r[k]))
                                                                if x not in HEAD_GENERIC)]
                if hits == ["object"]:
                    swap_sides()
                    flags.append("creditor_by_wording")
    if (r.get("relation") == "shareholder_of" and r.get("pct") is None and r.get("shares") is None
            and r.get("amount_tnd") is None):
        rest = qf
        for side in ("subject", "object"):
            if r.get(side):
                rest = rest.replace(fold(r[side]), " ")
        if BOARD_ROW.search(rest) and not HOLD_WORD.search(rest):
            r["relation"] = "director_of"           # a board table row / board list read as a holding
            flags.append("board_row_not_holding")
    if r.get("relation") == "auditor_of" and r.get("subject") and r.get("object") and not report and text:
        tf0 = fold(text[:1500])
        m = re.search(r"\bau capital\b|siege social", tf0)
        head = set(re.findall(r"[a-z0-9]+", tf0[:m.start()] if m else tf0[:300]))
        if head and in_head(r["subject"], head) and not in_head(r["object"], head):
            swap_sides()                             # "Comar Investissement auditor_of Cabinet FINOR"
    if r.get("relation") == "absorbed_by" and r.get("subject") and r.get("object"):
        if report and qf and not MERGER_WORD.search(qf):
            r["relation"] = "related_party"         # a purchase of premises written as a merger
            r["role"] = r.get("role") or "acquisition"
            flags.append("not_merger")
        else:
            def named(window):                       # the side whose name opens / closes a short window of the quote
                hits = [side for side in ("subject", "object") if fold(r[side]) and fold(r[side]) in window]
                if not hits:
                    hits = [side for side in ("subject", "object")
                            if any(w in window for w in re.findall(r"[a-z0-9]{4,}", fold(r[side])) if w not in HEAD_GENERIC)]
                return hits[0] if len(hits) == 1 else ""
            absorber = ""
            m = re.search(r"\babsorb\w*\b[^.]{0,200}?\bpar\s+(?:la |le |l')?(?:societe |ste )?", qf)
            if m:                                    # "absorption de X par Y", "absorption par Y de X", "absorbée par Y"
                absorber = named(qf[m.end():m.end() + 40])
            if not absorber:
                m = re.search(r"\ba absorbe\b", qf)  # "Y a absorbé X"
                if m:
                    absorber = named(qf[max(0, m.start() - 60):m.start()])
            if absorber == "subject":
                swap_sides()
    if r.get("relation") == "lender_to" and not LOAN_WORD.search(qf):
        if DEPOSIT.search(qf):
            r["relation"], r["role"] = "related_party", "dépôts"   # balances of a fund's accounts at the bank
            flags.append("deposit_not_loan")
        elif LEASE_WORD.search(qf) or LEASE_WORD.search(fold(r.get("role") or "")):
            r["relation"], r["role"] = "related_party", "location"  # premises let, not a loan
            flags.append("lease_not_loan")
    if (BLOCKED.search(qf) and r.get("relation") in ("related_party", "supplier_of", "lender_to")) or (
            (BLOCKED.search(qf) or SUBSCRIBED_AT.search(qf)) and r.get("relation") == "shareholder_of"
            and r.get("pct") is None and r.get("shares") is None
            and (r.get("subject_kind") == "bank" or BANK_NAME.search(fold(r.get("subject") or "")))):
        flags.append("blocked_account")
    if (r.get("relation") == "related_party" and "person" in (r.get("subject_kind"), r.get("object_kind"))
            and DELEGATION.search(qf)):
        flags.append("delegation_of_powers")
    if (r.get("relation") == "related_party" and "person" in (r.get("subject_kind"), r.get("object_kind"))
            and COURT_REL.search(qf)):
        if re.search(r"\bcurateurs?\b", qf) and r.get("object_kind") != "person" and r.get("subject_kind") == "person":
            # court-appointed curators supervising companies (Abdennadher group 2025): a dated distress sign -> kept as
            # director_of role curateur = graph court_officer_of (never a board interlock)
            r["relation"], r["role"] = "director_of", "curateur"
            flags.append("court_curator")
        else:
            flags.append("court_officer_related")
    for side in ("subject", "object"):
        nm = fold(r.get(side) or "")
        if LAWYER.search(nm) and r.get("relation") not in ("shareholder_of", "director_of", "subsidiary_of"):
            flags.append(f"lawyer_{side}")
        if (r.get("relation") in ("guarantor_of", "lender_to", "related_party", "creditor_of") and BOND_YEAR.search(nm)
                and BOND_QUOTE.search(qf) and text):
            issuer = head_issuer(text)
            if issuer and fold(issuer) != fold(r.get("subject" if side == "object" else "object") or ""):
                r[side], r[f"{side}_kind"], r[f"{side}_id"] = issuer, "company", None
                flags.append(f"{side}_bond_to_issuer")
    # board written company -> member ("AIR LIQUIDE TUNISIE SERVICES director_of François ABRIAL / Banque de Tunisie",
    # session 5): a person has no board; the notice's own company (named in its head) is the board, not a member
    if r.get("relation") == "director_of" and r.get("subject") and r.get("object") and r.get("subject_kind") != "person":
        tf0 = fold(text[:1500]) if text else ""
        m = re.search(r"\bau capital\b|siege social", tf0)
        head = set(re.findall(r"[a-z0-9]+", tf0[:m.start()] if m else tf0[:300]))
        if r.get("object_kind") == "person" or (not report and head and in_head(r["subject"], head)
                                                and not in_head(r["object"], head)):
            for a in ("", "_kind", "_id"):
                r[f"subject{a}"], r[f"object{a}"] = r.get(f"object{a}"), r.get(f"subject{a}")
            flags.append("direction_swapped")
    for side in ("subject", "object"):
        if r.get(side) and BOND.match(fold(r[side])):
            issuer = head_issuer(text)
            if issuer:
                r[side], r[f"{side}_kind"], r[f"{side}_id"] = issuer, "company", None
                flags.append(f"{side}_bond_to_issuer")
    for side in ("subject", "object"):
        name = fold(r.get(side) or "").strip(" .")
        if GENERIC_PARTY.match(name) or NON_PARTY.match(name) or GENERIC_PARTY.match(re.sub(r"\s", "", name)) or COLLECTIVE.match(name) or CATEGORY.match(re.sub(r"[\s\-]", "", re.sub(r"^[a-z0-9]{1,2}\s*[).\-/]\s*", "", name)).lstrip("'\"*.,")):
            flags.append(f"generic_{side}")
        elif ASSOCIATION.match(name) or (r.get(f"{side}_kind") == "other" and r.get("relation") == "director_of"
                                         and ASSOC_QUOTE.search(qf)):
            flags.append(f"association_{side}")
        elif PROPERTY.match(name) or PROPERTY_ANY.search(name):
            flags.append(f"property_{side}")
        elif r.get(f"{side}_kind") == "person" and ROLE_AS_NAME.match(name):
            flags.append(f"generic_{side}_role")
        if INFRA.search(name) and (r.get("relation") in ("related_party", "supplier_of", "lender_to")
                                   or (side == "subject" and r.get("relation") == "shareholder_of")):
            flags.append(f"infrastructure_{side}")      # "STICODEVAM shareholder_of ATB" (shares registered there)
    if r.get("relation") in ("creditor_of", "lender_to", "guarantor_of") and r.get("object_kind") == "person":
        flags.append("private_debtor")                  # a private person's debt (court distribution): not kept
    elif (r.get("relation") in ("creditor_of", "lender_to", "guarantor_of") and r.get("subject_kind") == "person") or (
            r.get("relation") in ("related_party", "guarantor_of", "creditor_of", "lender_to")
            and "person" in (r.get("subject_kind"), r.get("object_kind")) and CAUTION.search(qf)):
        flags.append("private_obligation")              # personal guarantee of a loan, employees' wage claims: a private
                                                        # person's debt / claim (court sales of session 5), not kept
    if report and "person" in (r.get("subject_kind"), r.get("object_kind")) and r.get("relation") not in (
            "director_of", "shareholder_of", "auditor_of"):
        flags.append("person_payment")                  # reports: pay, loans, fees of named persons = personal data
    if r.get("subject_kind") == "person" and r.get("object_kind") == "person":
        flags.append("private_transaction")             # a shop sold / leased between two private persons: no company link
    if r.get("relation") in ("related_party", "supplier_of", "lender_to") and (
            MARKET_SERVICE.search(qf) or MARKET_SERVICE.search(fold(r.get("role") or ""))):
        r["relation"], r["role"] = "related_party", "market_service"
        flags.append("market_service")
        # direction: provider -> issuer. The issuer is named in the notice head (pieces 2.. carry it too); the model wrote
        # both ways on the same notice in two runs ("ELECTROSTAR -> BNA Capitaux" / "BNA Capitaux -> ELECTROSTAR")
        tf0 = fold(text[:1500]) if text else ""
        m = re.search(r"\bau capital\b|siege social", tf0)
        head = set(re.findall(r"[a-z0-9]+", tf0[:m.start()] if m else tf0[:300]))
        if (not report and head and r.get("subject") and r.get("object") and in_head(r["subject"], head)
                and not in_head(r["object"], head)):     # reports: the head company is the reporting one, either side
            for a in ("", "_kind", "_id"):
                r[f"subject{a}"], r[f"object{a}"] = r.get(f"object{a}"), r.get(f"subject{a}")
            flags.append("direction_swapped")
    r["flags"] = flags
    r["ok"] = not any(map(blocking, flags))
    return r


def blocking(flag: str) -> bool:
    """A check flag that drops the link (the others only record a fix)."""
    return (flag.startswith(("bad_", "generic_", "infrastructure_", "association_", "property_", "lawyer_"))
            or flag in ("quote_not_found", "private_debtor", "private_transaction", "private_obligation", "person_payment",
                        "fund_units", "self_scope_row", "blocked_account", "court_officer_related", "delegation_of_powers"))


# personal data inside a STORED quote (relations_all.csv, graph evidence, viewer): ID card numbers, home addresses, birth
# dates are replaced. Applied when results are written, not in check() (the quote must still be found in the text).
RED_CIN = re.compile(r"(?:\b(?:titulaire de (?:la )?)?(?:C\.?\s?I\.?\s?N\.?|carte d'identit[ée](?: nationale)?|passeport)\s*"
                     r"(?:n°|no|n|numéro|num)?\.?\s*:?\s*[A-Z]?\d[\d\s]{5,10}\d)|\b\d{8}\b(?=\s*(?:délivrée|du\s+\d|,? ?demeurant))",
                     re.I)
RED_BIRTH = re.compile(r"\bn[ée]e?s?\s+(?:le\s+|en\s+)?\d[^,;()]{0,40}|\bnée?s?\s+à\s+[^,;()]{1,40}", re.I)
RED_ADDR = re.compile(r"\b(?:demeurant|domicili[ée]e?s?|r[ée]sidant|habitant)s?\b(?!\s+(?:impay|d[ûu]s?\b|due|à payer|a payer|en suspens))", re.I)
RED_ADDR2 = re.compile(r"\badresse\s*:\s*[^;|\n]*", re.I)            # founders' lists of the RNE era: "Adresse : CITE ZITOUNA"
# the address ends at the next clause: ";" "(" ")", " et <Name>", ", <article / verb / label>", ". ", 200 characters
ADDR_END = re.compile(r"[;()]|\.\s|\s+(?=(?:a|ont|est|sont|ayant|avait|avaient)\s+(?:c[ée]d[ée]|vendu|lou[ée]|donn[ée]|[ée]t[ée]|acquis|confi[ée]|consenti|apport[ée]|nomm[ée]|d[ée]clar[ée]|souscrit|transf[ée]r[ée])\b)|\s+et\s+(?=(?:M|Mme|Mlle|Mr|Monsieur|Madame)\b|[A-ZÉ][a-zé]+\s+[A-ZÉ])|,\s*(?=(?:un|une|la totalit"
                      r"|a\s|ont\s|le\s|les\s|l'|en\s|agissant|titulaire|n[ée]e?s?\s|et\s|qui\s|pour\s|dont\s|au capital|de nationalit"
                      r"|ci-apr|propri|g[ée]rant|associ|ayant|immatricul|inscrit|repr[ée]sent|son\s|sa\s|ses\s|ceci|cette|ce\s|par\s|suivant"
                      r"|à titre|a titre|aux\s|d'une|d'un|du\s|des\s|sous\s|enregistr|C\.?I\.?N|\[CIN\]|cin\b|MF|RC)\b)", re.I)


def redact_personal(quote: str) -> str:
    if not quote:
        return quote
    q = RED_CIN.sub("[CIN]", quote)
    q = RED_BIRTH.sub("né(e) [date]", q)
    q = RED_ADDR2.sub("Adresse : [adresse]", q)
    out, pos = [], 0
    for m in RED_ADDR.finditer(q):
        if m.start() < pos:
            continue
        e = ADDR_END.search(q, m.end() + 2)
        end = min(e.start() if e else len(q), m.end() + 200)
        out += [q[pos:m.start()], "demeurant [adresse]"]
        pos = end
    return "".join(out) + q[pos:]


# answers that never end (the model's reasoning loops until the output cap or the timeout): asked again ONCE with the
# fallback settings (LLM_FALLBACK_EXTRA_BODY, e.g. '{"think": "low"}': ~4x faster, recall 0.58 vs 0.89 on the gold set);
# the record says so ("fallback")
RETRY_WITH_FALLBACK = ("output budget used up", "timeout after")


def fallback_llm():
    fb = os.environ.get("LLM_FALLBACK_EXTRA_BODY")
    if not fb:
        return None
    from ownership.engine.llm import get_llm
    old = os.environ.get("LLM_EXTRA_BODY")
    os.environ["LLM_EXTRA_BODY"] = fb
    try:
        f = get_llm()
    finally:
        if old is None:
            os.environ.pop("LLM_EXTRA_BODY", None)
        else:
            os.environ["LLM_EXTRA_BODY"] = old
    tag = f"{getattr(f, 'name', 'llm')}+{fb}"
    for o in (f, getattr(f, "inner", None)):             # own cache key (the cache key holds the inner name)
        if o is not None:
            o.name = tag
    return f


def run(llm, notices: list[dict], out: Path, workers: int = 1, max_chars: int = 12000, max_minutes: float = 0,
        fallback=None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    dest = out / "relations.jsonl"
    done = set()
    if dest.exists():
        for line in dest.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
                if not rec.get("error"):
                    done.add(rec["id"])
            except json.JSONDecodeError:
                pass
    todo = [n for n in notices if n["id"] not in done]
    print(f"{getattr(llm, 'name', 'llm')}: {len(todo)} notices to do ({len(done)} done)", flush=True)

    deadline = time.time() + max_minutes * 60 if max_minutes else None

    def one(n):
        t0 = time.time()
        if deadline and t0 > deadline:          # time budget used up: leave the rest for the next session
            return None
        used = None
        try:
            try:
                res = llm.structured(guide_for(n), prompt_for(n, max_chars), SCHEMA, TOOL)
            except Exception as e:
                if not (fallback and any(s in str(e) for s in RETRY_WITH_FALLBACK)):
                    raise
                used = f"{fallback.name} after: {str(e)[:80]}"
                res = fallback.structured(guide_for(n), prompt_for(n, max_chars), SCHEMA, TOOL)
            rels = res.get("relations") if isinstance(res, dict) else None
            if not isinstance(rels, list):
                raise ValueError("no 'relations' list in the answer")
            tf, ids = fold(n["text"]), labelled_ids(n["text"])
            rep_ = n.get("source") in REPORT_SOURCES
            rels = [check(r, tf, n["text"], ids, report=rep_, period=n.get("period") if rep_ else None, topics=n.get("topics"))
                    for r in rels if isinstance(r, dict)]
            rec = {"id": n["id"], "model": getattr(llm, "name", "llm"), "seconds": round(time.time() - t0, 2),
                   "error": None, "relations": rels}
            if isinstance(res, dict) and res.get("_truncated"):
                rec["truncated"] = True             # answer cut by the output cap: the complete items were kept
            if used:
                rec["fallback"] = used
            return rec
        except Exception as e:                  # one bad notice must not stop a long run
            return {"id": n["id"], "model": getattr(llm, "name", "llm"), "seconds": round(time.time() - t0, 2),
                    "error": f"{type(e).__name__}: {str(e)[:300]}", "relations": []}

    n_ok = n_err = 0
    with open(dest, "a", encoding="utf-8") as fh, ThreadPoolExecutor(max_workers=workers) as ex:
        for rec in ex.map(one, todo):
            if rec is None:
                continue
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            n_err += bool(rec["error"])
            n_ok += not rec["error"]
    flatten(dest, out / "relations.csv")
    print(f"done: {n_ok} ok, {n_err} errors -> {dest}", flush=True)


def latest(dest: Path) -> dict:
    """Last record per notice id (a re-run after an error appends a new line)."""
    recs = {}
    for line in dest.read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec["id"] not in recs or not rec.get("error"):
            recs[rec["id"]] = rec
    return recs


def flatten(dest: Path, csv_path: Path) -> None:
    import csv
    cols = list(SCHEMA["properties"]["relations"]["items"]["properties"]) + ["ok", "flags"]
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["notice_id", "model"] + cols)
        for rec in latest(dest).values():
            for r in rec["relations"]:
                w.writerow([rec["id"], rec["model"]] + [";".join(r.get(c) or []) if c == "flags" else r.get(c) for c in cols])


def recheck(dest: Path, notices: list[dict]) -> None:
    """Re-run the deterministic checks on an existing relations.jsonl (after a change to check(): no new LLM call);
    the original file is kept as relations.raw.jsonl."""
    texts = {n["id"]: n["text"] for n in notices}
    by_id = {n["id"]: n for n in notices}
    raw = dest.with_name("relations.raw.jsonl")
    if not raw.exists():
        raw.write_bytes(dest.read_bytes())
    with open(dest, "w", encoding="utf-8") as fh:
        for rec in latest(raw).values():
            t = texts.get(rec["id"])
            if t is not None:
                ids = labelled_ids(t)
                rep_ = by_id[rec["id"]].get("source") in REPORT_SOURCES
                per = by_id[rec["id"]].get("period") if rep_ else None
                rec["relations"] = [check(r, fold(t), t, ids, report=rep_, period=per, topics=by_id[rec["id"]].get("topics"))
                                    for r in rec["relations"]]
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    flatten(dest, dest.with_name("relations.csv"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--notices", required=True, help="jsonl with id, text (+ year, ref, published)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("LLM_CONCURRENCY", 1)))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-chars", type=int, default=12000)
    ap.add_argument("--max-minutes", type=float, default=0, help="stop starting notices after this many minutes")
    ap.add_argument("--recheck", action="store_true", help="only re-run the checks on <out>/relations.jsonl (no LLM)")
    a = ap.parse_args()
    if a.recheck:
        notices = [json.loads(line) for line in open(a.notices, encoding="utf-8") if line.strip()]
        return recheck(Path(a.out) / "relations.jsonl", notices)
    from ownership.engine.llm import get_llm
    notices = [json.loads(line) for line in open(a.notices, encoding="utf-8") if line.strip()]
    if a.limit:
        notices = notices[:a.limit]
    run(get_llm(), notices, Path(a.out), a.workers, a.max_chars, a.max_minutes, fallback=fallback_llm())


if __name__ == "__main__":
    main()
