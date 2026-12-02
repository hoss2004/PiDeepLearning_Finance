"""Find the JORT legal notices that concern companies of the BVMT data, listed or not (no LLM).

    python -m ownership.collector.scrapers.jort_match --out test4        (after `jort split`; reads <out>/bvmt and <out>/jort)

Names (-> <out>/jort/names.csv: entity_id, name, variant, kind, source):
  listed     issuer snapshot (company name, ticker), histdata issuers (short / legal / referentiel name)
  unlisted   companies among the issuer-page shareholders and board members, hors-cote auction companies,
             company declarants of insider declarations (with RC number) and threshold declarations
Persons are left out (only companies are searched). Each name gives variants: the folded name without legal-form
words ("STE", "SA", "LA SOCIETE"…), and each part of "Long name - ACRONYM". Single-word variants need 5+ letters and
a word that is not a common company word; variants found in > 1 % of the notices, and one-word variants written in
lower case in 20 %+ of their uses (5+ times) (ordinary words: "esprit", "moteur"), are marked generic (multi-word generic
variants are still used in titles / heads).

Matching: notice text folded like the linker (accents, case, punctuation) and looked up by token n-grams.
Outputs in <out>/jort/:
  notice_matches.csv   one row per (notice, entity): where = title | head (first 400 folded chars) | body;
                       `about` = 1 when the entity is in the title/head or is the notice's parsed company, and is not
                       role = creditor (bank suing / seizing, capital deposited with it) or address ("à côté de la BT")
  entity_hits.csv      per entity: notices, notices about it, years, event counts
  selected.jsonl       notices about at least one entity (full text + matches) -> LLM extraction later
  entity_rne.csv       entity -> company ID (IU) carried by most notices about it (2+ notices, 40 %+), + RNE name;
                       name_check = share of the entity's words in the RNE name (low = subsidiary / renamed / wrong)
                       Notices carrying another company's ID -> role other_company (about = 0); a name whose notices
                       carry 5+ IDs without a dominant one -> role ambiguous_name ("EL HANA", "MARHABA": many companies)
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from ownership.collector.scrapers.bvmt_pricehist import key
from ownership.collector.scrapers.jort_events import load_rne, norm_iu, rne_paths

LEGAL = {"SOCIETE", "STE", "STE.", "SA", "S A", "SARL", "SUARL", "SAS", "LLC", "LTD", "LIMITED", "INC", "COMPANY", "CO",
         "FIRM", "CIE", "SPA", "PLC", "GMBH", "AG", "NV", "BV"}
LEAD = re.compile(r"^(?:LA |LE |LES |L )?(?:SOCIETE |STE |FIRM )?")      # GROUPE kept: "GROUPE DRISS" != "Driss"
PERSON = re.compile(r"^(?:M|MR|MME|MLLE|MONSIEUR|MADAME|MRS|MS|DR|FEU|HERITIERS|FAMILLE|FAMILY|CONSORTS)\b|\bFEU\b|\bFAMILLE\b|\bHERITIERS\b")
GENERIC = re.compile(r"SHAREHOLDERS|ACTIONNAIRES|OTHER|AUTRES|PUBLIC|DIVERS|PERSONNES PHYSIQUES|PERSONNES MORALES|"
                     r"TUNISIAN STATE|TUNISIAN GOVERNMENT|^ETAT\b|ETAT TUNISIEN|FLOTTANT|FREE FLOAT|INSTITUTIONNELS|ETRANGERS|"
                     r"RESIDENTS|EMPLOYEES|PERSONNEL|SALARIES|^CNSS$|^CNRPS$")
COMMON = set("""BANQUE BANK ASSURANCE ASSURANCES TUNISIE TUNISIENNE TUNISIEN TUNIS HOLDING GROUP GROUPE INTERNATIONAL INTERNATIONALE
INVEST INVESTMENT CAPITAL FINANCE FINANCIERE LEASING SICAR SICAF SICAV FUND FONDS INDUSTRIE INDUSTRIES INDUSTRIELLE
IMMOBILIERE TRADING DISTRIBUTION SERVICES COMMERCE GENERAL GENERALE NATIONALE NATIONAL CENTRALE CENTRAL DEVELOPPEMENT
PARTICIPATIONS PARTICIPATION GESTION MANAGEMENT CONSULTING TOURISME TOURISTIQUE HOTEL HOTELS AFRICA AFRIQUE ARAB ARABE
MAGHREB MEDITERRANEE EQUITY PARTNERS PROMOTION CREDIT EPARGNE SECURITE CONSTRUCTION TRAVAUX TRANSPORT COMMUNICATION
TECHNOLOGIES SYSTEMS SOLUTIONS ENERGIE PRODUCTION UNION MUTUELLE CAISSE OFFICE AGENCE CENTRE INSTITUT ETUDES PLACEMENT
SICAV PLUS STAR PRIME ACTION ACTIONS DROITS CARTE TUNISIA TUNISIAN NORD SUD CENTRE EST OUEST""".split())


CREDITOR = re.compile(r"\b(?:POURSUIVANT\w*|SAISISSANT\w*|SAISISSANTE|CREANCIER\w*|REQUERANT\w*|DEMANDEUR\w*|"
                      r"A LA REQUETE D\w*|AU PROFIT D\w*|EN FAVEUR D\w*|DEPOSE\w* (?:AUPRES|A|CHEZ)|LIBERE\w*)\b[^.]{0,80}$")


def name_check(entity: str, rne_name: str) -> float | str:
    """share of the entity name's distinctive words found in the RNE name ('' when the RNE name has no Latin letters)."""
    if not re.search(r"[A-Za-z]{3}", rne_name or ""):
        return ""
    stop = LEGAL | {"DE", "DES", "DU", "D", "L", "LA", "LE", "LES", "ET", "EN", "AU", "AUX", "A"}
    a = {t for t in fold(entity).split() if t not in stop and len(t) > 1}
    b = set(fold(rne_name).split()) | {fold(rne_name).replace(" ", "")}
    return round(sum(t in b or any(t in x for x in b) for t in a) / len(a), 2) if a else ""


def fold(s) -> str:
    return key(s)


FW = {"DE", "DES", "DU", "D", "L", "LA", "LE", "LES", "ET", "EN", "AU", "AUX", "A"}
ACRONYM = re.compile(r"\b(?:[A-Za-z]{1,3}\.){2,}[A-Za-z]{0,3}\b\.?")


def variants(name: str, known: bool = False) -> list[str]:
    """Search forms of one name. known = a listed company's own name (common words allowed)."""
    out = []
    name = ACRONYM.sub(lambda m: m.group(0).replace(".", ""), str(name))       # SO.SA.TU.C -> SOSATUC, S.A -> SA
    name = re.sub(r"\s[-–—]\s*(?:actions?|droits?\b.*|DA\b.*|DS\b.*)\s*[-–—]?\s*$", "", name, flags=re.I)
    name = re.sub(r"\((?:[^)]*\b(?:actions?|repr[ée]sente|du\s+K|capital|propri[ée]t[ée]|CI)\b[^)]*)\)?|\(repr[ée]sente.*$", " ",
                  str(name), flags=re.I)
    name = re.sub(r"\s+-?\s*Lib\s*\d+\s*%.*$", "", name, flags=re.I)
    parts = [name] + [p for p in re.split(r"\s+[-–—]\s*|\s*[-–—]\s+|\(|\)|/", name) if p.strip()]
    for p in parts:
        k = re.sub(r"\bS A R L\b|\bS U A R L\b|\bS A S\b|\bS A\b", " ", fold(p))
        k = LEAD.sub("", " ".join(k.split()))
        toks = [t for t in k.split() if t not in LEGAL]
        while toks and toks[-1] in FW:
            toks.pop()
        while toks and toks[0] in FW:
            toks.pop(0)
        v = " ".join(toks)
        if not v or PERSON.search(fold(p)) or GENERIC.search(v) or re.search(r"\d", v):
            continue
        letters = sum(c.isalpha() for c in v)
        if len(toks) == 1 and (letters < 5 or toks[0] in COMMON):
            continue
        if len(toks) > 1 and (letters < 6 or (not known and all(t in COMMON or t in FW for t in toks))):
            continue
        out.append(v)
    return list(dict.fromkeys(out))


def read(p: Path) -> pd.DataFrame:
    return pd.read_csv(p, dtype=str, keep_default_na=False) if p.exists() else pd.DataFrame()


def build_names(bv: Path) -> pd.DataFrame:
    rows = []

    def add(eid, name, kind, source):
        for v in variants(name, known=kind == "listed" and source != "ticker"):
            rows.append({"entity_id": eid, "name": name, "variant": v, "kind": kind, "source": source})

    snaps = sorted((bv / "issuer_snapshots").glob("*/issuers.csv"))
    snap = snaps[-1].parent if snaps else None
    ticker_isin = {}
    if snap:
        iss = read(snap / "issuers.csv")
        for r in iss.itertuples():
            if not r.isin:
                continue
            ticker_isin[fold(r.ticker)] = r.isin
            add(r.isin, r.company_name, "listed", "issuer_page")
            if len(fold(r.ticker).replace(" ", "")) >= 4:
                add(r.isin, r.ticker, "listed", "ticker")
    for r in read(bv / "histdata" / "derived" / "issuers.csv").itertuples():
        isin = ticker_isin.get(fold(r.ticker))
        if isin:
            for n in (r.name_fr, r.legal_name, r.referentiel_name):
                add(isin, n, "listed", "histdata_issuers")
    if snap:
        for r in read(snap / "shareholders.csv").itertuples():
            if r.holder_security_id or r.is_residual == "1":
                continue
            add("NAME:" + fold(r.shareholder), r.shareholder, "unlisted", "shareholder")
        for r in read(snap / "board.csv").itertuples():
            if r.member_kind == "organisation" and not r.member_security_id:
                add("NAME:" + fold(r.member), r.member, "unlisted", "board")
            if r.on_behalf_of and not r.behalf_security_id:
                add("NAME:" + fold(r.on_behalf_of), r.on_behalf_of, "unlisted", "board_behalf")
    for name in read(bv / "hors_cote_auctions.csv").get("company", pd.Series(dtype=str)).drop_duplicates():
        # 2006 rows merged with rights / bond lines or dates ("Da MAGHREBIA cp 17 3/4 1998 …", "le 19-04-2006 …") -> skip
        if re.search(r"\d", re.sub(r"\(.*?\)", "", name)) or re.match(r"(?:D[as]|E\.\s?O\.?|le)\s", name):
            continue
        add("NAME:" + fold(name), name, "unlisted", "hors_cote")
    ins = read(bv / "insider_declarations.csv")
    for r in ins[ins.get("declarant_rc", pd.Series("", index=ins.index)) != ""].itertuples() if len(ins) else []:
        add("RC:" + r.declarant_rc, r.declarant, "unlisted", "insider_declarant")
    thr = read(bv / "threshold_declarations.csv")
    for name in thr.get("declarant", pd.Series(dtype=str)).drop_duplicates():
        if re.search(r"\b(?:STE|SOCIETE|SA|SARL|HOLDING|GROUP|BANK|BANQUE|SICAR|SICAF|FUND|FONDS|INVEST|CAPITAL|ASSURANCES?|LEASING|"
                     r"CORPORATION|FINANCE|COMPANY|LIMITED|LTD|LLC)\b", fold(name)):
            add("NAME:" + fold(name), name, "unlisted", "threshold_declarant")
    d = pd.DataFrame(rows).drop_duplicates(["entity_id", "variant"])
    # one variant -> one entity; listed wins, else the entity with most sources
    owner = {}
    for v, g in d.groupby("variant"):
        listed = g[g.kind == "listed"]
        owner[v] = (listed if len(listed) else g).entity_id.value_counts().index[0]
    d = d[d.apply(lambda r: owner[r.variant] == r.entity_id, axis=1)]
    # names of one unlisted entity under several ids (spellings) are kept apart; the LLM phase / RNE merges them
    return d.reset_index(drop=True)


class Finder:
    def __init__(self, variants: dict[str, str]):
        self.by_first = defaultdict(list)
        for v, eid in variants.items():
            t = tuple(v.split())
            self.by_first[t[0]].append((t, eid, v))
        for k in self.by_first:
            self.by_first[k].sort(key=lambda x: -len(x[0]))

    def find(self, folded: str) -> list[tuple[str, str, int]]:
        toks = folded.split()
        pos, out, i = [], [], 0
        # character offset of each token (for the head / body split)
        off = 0
        for t in toks:
            pos.append(off)
            off += len(t) + 1
        while i < len(toks):
            for t, eid, v in self.by_first.get(toks[i], ()):
                if tuple(toks[i:i + len(t)]) == t:
                    out.append((eid, v, pos[i]))
                    i += len(t) - 1
                    break
            i += 1
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="raw")
    ap.add_argument("--rne-csv", default=None, help="default: see jort_events.rne_paths()")
    ap.add_argument("--rne-db", default=None)
    ap.add_argument("--generic-share", type=float, default=0.01, help="variants in more notices than this share are not used")
    a = ap.parse_args()
    out = Path(a.out)
    jo = out / "jort"
    names = build_names(out / "bvmt")
    finder = Finder(dict(zip(names.variant, names.entity_id)))
    singles = {v for v in names.variant if " " not in v}
    # pass 1 (streamed: notices.jsonl is ~1 GB): matches per notice, notice count per variant, lower-case uses
    found, per_var, lower, anycase, n_notices = {}, Counter(), Counter(), Counter(), 0
    word_rx = re.compile(r"\b[A-Za-zÀ-ÖØ-öø-ÿ]{5,}\b")
    with (jo / "notices.jsonl").open(encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            n = json.loads(line)
            n_notices += 1
            f = finder.find(fold(n["text"]))
            if f:
                found[idx] = f
                per_var.update({x[1] for x in f})
            for w in word_rx.findall(n["text"]):
                k = fold(w)
                if k in singles:
                    anycase[k] += 1
                    lower[k] += w.islower()
    limit = max(20, a.generic_share * n_notices)
    generic = {v for v, c in per_var.items() if c > limit}
    # one-word names that are ordinary words: written in lower case in the notices ("esprit", "moteur", "glace")
    generic |= {v for v, c in lower.items() if c >= 5 and c >= 0.2 * anycase[v]}
    names["generic"] = names.variant.isin(generic).astype(int)
    names["n_notices"] = names.variant.map(per_var).fillna(0).astype(int)
    names.to_csv(jo / "names.csv", index=False)
    ent_name = names.drop_duplicates("entity_id").set_index("entity_id").name.to_dict()
    ent_kind = names.drop_duplicates("entity_id").set_index("entity_id").kind.to_dict()

    rows = []
    with (jo / "notices.jsonl").open(encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            if idx not in found:
                continue
            f = found[idx]
            n = json.loads(line)
            ftitle, ftext = fold(n.get("title", "")), fold(n["text"])
            comp = fold(n.get("company", ""))
            best = {}
            for eid, v, p in f:
                if v in generic and (" " not in v or p >= 400 and v not in ftitle):
                    continue      # generic: one-word -> never; several words (depositary banks) -> only title / head
                where = "title" if v in ftitle else "head" if p < 400 else "body"
                rank = {"title": 0, "head": 1, "body": 2}[where]
                if eid not in best or rank < best[eid][1]:
                    best[eid] = (v, rank, where)
            if not best:
                continue
            ms = []
            for eid, (v, _, where) in best.items():
                about = int(where != "body" or bool(comp and (v in comp or comp in v)))
                role = ""
                i = ftext.find(v)
                before = ftext[max(0, i - 160):i] if i >= 0 else ""
                if CREDITOR.search(before):
                    role, about = "creditor", 0          # bank suing / seizing (court sales, creditor notices)
                elif re.search(r"\b(?:A COTE DE|EN FACE DE|PRES DE|AU SIEGE DE|IMMEUBLE)\s+(?:LA |L |DE LA )?$", before):
                    role, about = "address", 0
                ms.append({"notice_id": n["id"], "year": n["year"], "published": n.get("published", ""), "ref": n.get("ref", ""),
                           "section": n.get("section", ""), "events": ";".join(n.get("events") or []), "entity_id": eid,
                           "entity_name": ent_name.get(eid, ""), "entity_kind": ent_kind.get(eid, ""), "variant": v,
                           "where": where, "role": role, "about": about, "notice_company": n.get("company", ""),
                           "notice_iu": norm_iu(n.get("unique_id", ""))})
            rows += ms
    m = pd.DataFrame(rows)
    # company ID (IU = RNE identifiantUnique) of each entity = the ID most notices about it carry; a notice that carries
    # ANOTHER company's ID is about that company (the entity is only mentioned); names spread over many IDs = ambiguous
    ent_iu, amb = {}, set()
    if len(m):
        ab = m[(m.about == 1) & (m.notice_iu != "")]
        for eid, g in ab.groupby("entity_id"):
            c = Counter(g.notice_iu)
            iu, k = c.most_common(1)[0]
            if k >= 2 and k >= 0.4 * len(g):
                ent_iu[eid] = (iu, k, round(k / len(g), 2), len(c))
            elif len(c) >= 5:
                amb.add(eid)
        m["entity_iu"] = m.entity_id.map(lambda e: ent_iu.get(e, ("",))[0])
        other = (m.about == 1) & (m.notice_iu != "") & (m.entity_iu != "") & (m.notice_iu != m.entity_iu)
        m.loc[other, ["about", "role"]] = [0, "other_company"]
        ambig = (m.about == 1) & m.entity_id.isin(amb)
        m.loc[ambig, ["about", "role"]] = [0, "ambiguous_name"]
        rne = load_rne(*rne_paths(Path(a.out), a.rne_csv, a.rne_db))
        er = [{"entity_id": e, "entity_name": ent_name.get(e, ""), "kind": ent_kind.get(e, ""), "iu": iu, "notices_with_iu": k,
               "share": sh, "distinct_ius": d, "rne_id": rne.get(iu, {}).get("rne_id", ""), "rne_name": rne.get(iu, {}).get("rne_name", ""),
               "rne_creation_year": rne.get(iu, {}).get("rne_creation_year", ""),
               "name_check": name_check(ent_name.get(e, ""), rne.get(iu, {}).get("rne_name", ""))}
              for e, (iu, k, sh, d) in ent_iu.items()]
        pd.DataFrame(er).sort_values("notices_with_iu", ascending=False).to_csv(jo / "entity_rne.csv", index=False)
    m.to_csv(jo / "notice_matches.csv", index=False)
    keep = defaultdict(list)
    for r in m[m.about == 1].itertuples() if len(m) else []:
        keep[r.notice_id].append({"entity_id": r.entity_id, "entity_name": r.entity_name, "entity_kind": r.entity_kind,
                                  "where": r.where})
    with (jo / "notices.jsonl").open(encoding="utf-8") as fh, (jo / "selected.jsonl").open("w", encoding="utf-8") as sel:
        for line in fh:
            nid = line[8:line.index('"', 8)] if line.startswith('{"id": "') else json.loads(line)["id"]
            if nid in keep:
                sel.write(json.dumps({**json.loads(line), "matches": keep[nid]}, ensure_ascii=False) + "\n")
    n_selected = len(keep)
    if len(m):
        ev = m.assign(ev=m.events.str.split(";")).explode("ev")
        g = m.groupby("entity_id").agg(entity_name=("entity_name", "first"), kind=("entity_kind", "first"),
                                       notices=("notice_id", "nunique"), about=("about", lambda x: int(x.astype(int).sum())),
                                       first_year=("year", "min"), last_year=("year", "max"))
        top_ev = ev[ev.about == 1].groupby("entity_id").ev.agg(lambda x: ";".join(f"{k}:{c}" for k, c in Counter(x[x != ""]).most_common(6)))
        g["events_about"] = top_ev
        g.sort_values("about", ascending=False).to_csv(jo / "entity_hits.csv")
        ab = m[m.about == 1]
        print(f"{len(names)} variants of {names.entity_id.nunique()} entities ({len(generic)} generic variants dropped)")
        print(f"{n_notices} notices: {m.notice_id.nunique()} mention an entity, {n_selected} are about one "
              f"({ab.entity_id.nunique()} entities: {ab[ab.entity_kind == 'listed'].entity_id.nunique()} listed, "
              f"{ab[ab.entity_kind == 'unlisted'].entity_id.nunique()} unlisted) -> {jo / 'selected.jsonl'}")
        print("  generic:", sorted(generic)[:30])
        print(f"  {len(ent_iu)} entities got a company ID (-> entity_rne.csv), {len(amb)} names ambiguous (many IDs); "
              f"roles: {m.role.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
