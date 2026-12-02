"""First graph tables from the collected data (no LLM): nodes + typed, dated, evidenced edges.

    python -m ownership.collector.scrapers.graph_tables --out test4        -> <out>/graph/nodes.csv, edges.csv, graph_report.txt

Node ids: listed share = its ISIN (delisted = NAME:<key> from the price history); a company with an RNE identifier
(JORT notices, entity_rne.csv) = RNE:<IU>; other companies = ORG:<folded name>; funds = FUND:<name>; persons =
PERSON:<folded name> (board members, declarants: name only, no other personal data).
Edge types (src -> dst):
  shareholder_of        holder -> company, value = % capital, date = as_of (issuer pages, latest snapshot)
  board_member_of       member -> company (role); board_seat_for: represented shareholder -> company
  auditor_of            audit firm -> company
  threshold_crossing    declarant -> target, value = % after, date = crossing date, attrs = direction
  acts_in_concert_with  concert party -> declarant (same declaration)
  insider_of            declarant -> issuer (link text); subsidiary_of when the link says "filiale de X"
  fund_holds            fund -> stock, value = market value TND, attrs = % of fund net assets, latest year-end per fund
  fund_lends_to         fund -> company (bonds held), value = TND, latest year-end per fund
  creditor_in_court     bank -> company (JORT court sales / creditor notices), value = n notices, date = last
  JORT notices read by the LLM (llm_full/relations_all.csv, confidence llm_checked): shareholder_of, board_member_of,
                        board_seat_for, auditor_of, subsidiary_of, absorbed_by, business_sold_to / _leased_to, lender_to,
                        creditor_of, guarantor_of, supplier_of, related_party; court_officer_of (liquidators, court
                        administrators), market_service_for (brokers / registrars / depositaries of an offering);
                        attrs action (holds / appointed / renewed / acquired / sold / ended / proposed), quote
  Company reports read by the LLM (llm_reports/relations_all.csv, same kinds; holdings tables, consolidation scopes,
                        shareholder structures, related-party agreements, board lists)
  subsidiary_of (GLEIF) child -> accounting-consolidating parent declared in the LEI register (gleif/, attrs level =
                        direct / ultimate), date = relationship start; nodes LEI:<lei> for foreign parents
Every edge: source table, evidence (file / url / notice id), confidence (reported | parsed | name_matched).
listed_links.csv: listed pairs linked directly or through a shared shareholder / board member / board-seat holder /
auditor (intermediaries linked to 2..15 listed companies; the state or the big audit firms link too many to say much).
"""
from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

import pandas as pd

from ownership.collector.scrapers.bvmt_pricehist import key
from ownership.collector.scrapers.edge_periods import annotate, build_periods, report_items, term_end
from ownership.collector.scrapers.graph_merge import canon, clean_name, merge_nodes, person_name
from ownership.collector.scrapers.jort_match import PERSON, variants


ORG_WORDS = re.compile(r"\b(?:STE|STES|SOCIETE|SOCIETES|STE|GROUPE|GROUP|SA|SARL|SUARL|SAS|HOLDING|BANK|BANQUE|ASSURANCES?|SICAR|SICAF|"
                       r"SICAV|FCP|FCPR|FUND|FONDS|INVEST|INVESTMENT|INVESTISSEMENT|CAPITAL|LEASING|FINANCE|FINANCIERE|COMPAGNIE|CIE|"
                       r"INTERNATIONAL|INTERNATIONALE|TRADING|INDUSTRIE|INDUSTRIES|INDUSTRIELLE|CORPORATION|CORP|LIMITED|LTD|LLC|"
                       r"TUNISIE|TUNISIA|TUNISIENNE|ETAT|STATE|OFFICE|CAISSE|UNION|MUTUELLE|PARTNERS|MANAGEMENT|GESTION|"
                       r"DEVELOPPEMENT|DEVELOPMENT|PARTICIPATIONS?|IMMOBILIERE|PROMOTION|AGENCE|CENTRE|INSTITUT|ASSOCIATION|"
                       r"CONSEIL|CONSULTING|AUDIT|EXPERTISE|CABINET|COMPTABLE|ASSOCIES|ET\s+ASSOCIES|COMMERCIALE|DISTRIBUTION|"
                       r"ENTREPRISES?|TRANSPORT|TOURISTIQUE|HOTEL|HOTELS|MINISTERE|MINISTRY|GOVERNMENT|GOUVERNEMENT|CDC|"
                       r"BNA|BIAT|STB|BH|ATB|UIB|BT|BTE|BTK|ABC|QNB|CNSS|CNRPS|CTAMA|GAT|STAR|COMAR|AMI|LLOYD|MAGHREBIA|LP|PLC|GMBH|AG|NV|BV|"
                       r"MERRILL|LYNCH|MORGAN|GOLDMAN|SACHS|SOCIETE GENERALE|BNP|PARIBAS|CREDIT|AGRICOLE|ASSET|SECURITIES|BROKERS?)\b")


WRONG_LISTED_IU = {"TN0001600154": "601571B",    # ATTIJARI BANK -> ATTIJARI SICAR
                   "TN0001000108": "496871T",    # MONOPRIX -> STE L'IMMOBILIERE DE MONOPRIX
                   "TN0006530018": "767652R"}    # SOTETEL -> S-R-S


def read(p: Path) -> pd.DataFrame:
    return pd.read_csv(p, dtype=str, keep_default_na=False, low_memory=False) if p.exists() else pd.DataFrame()


# audit networks written many ways ("AMC Ernst & Young Firm,", "Cabinet FINOR", "FINOR firm,", "ECC Mazars", "F.M.B.Z KPMG
# Tunisie") -> one node each
AUDIT_NETWORK = [(re.compile(p, re.I), n) for p, n in (
    (r"ernst\s*(?:&|and|et)?\s*young|\bEY\b", "AMC ERNST & YOUNG"), (r"mazars", "ECC MAZARS"), (r"kpmg", "FMBZ KPMG TUNISIE"),
    (r"deloitte", "DELOITTE TUNISIE"), (r"price\s*water\s*house|\bpwc\b|\bm\.?\s*t\.?\s*b\.?\s*f\b", "PWC TUNISIE"), (r"\bfinor\b", "FINOR"),
    (r"grant\s+thornton", "GRANT THORNTON TUNISIE"), (r"\bbdo\b", "BDO TUNISIE"))]
SHARED_AUDITOR_MAX = 4           # an auditor of more listed companies (big networks) says nothing about a pair
STATE_ISIN = "TN0008000697"      # "ETAT TUNISIEN" in the exchange's security master (Treasury bonds)


def org_key(k: str) -> str:
    """ORG node key: one firm written several ways is one node ("Cabinet «Conseil Audit Formation" = "Conseil Audit Formation
    (CAF)", "La Générale d'Audit et Conseil" = "La Générale d’Audit & Conseil", "Cabinet CRG audit" = "CRG audit")."""
    w = re.sub(r"^(?:LE |LA )?(?:CABINET|BUREAU)\s+(?=\S)", "", k).split()
    w = [x for x in w if x != "ET"]
    if len(w) > 2 and len(w[-1]) >= 2 and w[-1] == "".join(x[0] for x in w[:-1] if x not in ("D", "DE", "DES", "DU", "L", "LA", "LE"))[:len(w[-1])]:
        w = w[:-1]                                     # trailing acronym of the name itself: "... FORMATION CAF"
    if len(w) > 1 and w[-1] in ("FIRM", "FIRME"):
        w = w[:-1]
    return " ".join(w) or k


class Ids:
    def __init__(self, out: Path):
        self.nodes: dict[str, dict] = {}
        self.var_iu: dict[str, str] = {}
        jo = out / "jort"
        names, er = read(jo / "names.csv"), read(jo / "entity_rne.csv")
        if len(names) and len(er):
            ent_iu = dict(zip(er.entity_id, er.iu))
            for v, e in zip(names.variant, names.entity_id):
                if e in ent_iu and not e.startswith("TN"):
                    self.var_iu[v] = ent_iu[e]
        self.listed_iu = dict(zip(er.entity_id, er.iu)) if len(er) else {}
        # registry ids taken from the JORT notices of ANOTHER company (checked against the RNE list names, 2026-11-15):
        # with them the notices of Attijari SICAR, L'Immobilière de Monoprix and S-R-S were sent to the listed company
        for sid, iu in WRONG_LISTED_IU.items():
            if self.listed_iu.get(sid) == iu:
                del self.listed_iu[sid]
        # securities that traded as SHARES (price panel 2004-2026): only these are "listed"; other ISINs are bond / Treasury
        # lines of an issuer (BTK, Enda Tamweel, bonds held by funds) and TN0008000697 = the State (bond issuer)
        ph = out / "bvmt" / "prices_history_plus.csv"
        self.share_ids = set(pd.read_csv(ph, usecols=["security_id"]).security_id.dropna()) if ph.exists() else set()
        # names known as companies (BVMT name variants, board organisations) are never persons
        self.org_keys = {key(n) for n in names.get("name", pd.Series(dtype=str))} if len(names) else set()

    def add(self, nid: str, name: str, kind: str, **attrs):
        n = self.nodes.setdefault(nid, {"node_id": nid, "name": name, "kind": kind})
        if not n["name"] and name:
            n["name"] = name
        for k, v in attrs.items():
            if v not in ("", None) and not n.get(k):
                n[k] = v
        return nid

    def company(self, name: str, sid: str = "", person_hint: bool = False, maybe_person: bool = False) -> str:
        name = " ".join(str(name or "").split())
        if not sid:
            name = clean_name(name)                    # "UFH qui détient 78% …" -> "UFH"; no name at all -> no node
            if not name:
                return ""
        if sid and (sid.startswith("TN") or sid.startswith("NAME:")):
            kind = ("delisted" if sid.startswith("NAME:") else "state" if sid == STATE_ISIN or re.match(r"(?i)etat\b", name)
                    else "listed" if (sid in self.share_ids or not self.share_ids) else "issuer")
            return self.add(sid, name, kind, rne_iu=self.listed_iu.get(sid, ""))
        name = re.sub(r"(?i)\s+\d+\s+(?:avenue|av\.?|rue|bd|boulevard|route|place|cit[ée]|imm\.?).*$|\s+\d{3,5}$", "", name).strip()
        name = next((n for rx, n in AUDIT_NETWORK if rx.search(name)), name)
        k = key(name)
        if not k:
            return ""
        k_legal = re.sub(r"\bS A R L\b", "SARL", re.sub(r"\bS A\b", "SA", k))
        orgish = bool(ORG_WORDS.search(k_legal)) or len(k.split()) > 5 or len(k.split()) < 2 or bool(re.search(r"\d", k))
        if person_hint or (PERSON.search(k) and not orgish) or (maybe_person and not orgish and k not in self.org_keys):
            return self.add("PERSON:" + re.sub(r"^(?:M|MR|MME|MLLE|MONSIEUR|MADAME|MRS|MS|DR)\s+", "", k), person_name(name), "person")
        for v in variants(name):
            if v in self.var_iu:
                return self.add("RNE:" + self.var_iu[v], name, "company", rne_iu=self.var_iu[v])
        if maybe_person and not orgish and k not in self.org_keys:
            return self.add("PERSON:" + k, person_name(name), "person")
        return self.add("ORG:" + org_key(k), name, "company")


def build(out: Path, extra: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """extra (optional dict) receives fund_obs / fund_cov: the full fund-statement history for edge_periods."""
    b = out / "bvmt"
    ids = Ids(out)
    E = []

    def edge(src, dst, typ, value="", unit="", date="", source="", evidence="", confidence="parsed", **attrs):
        if src and dst and src != dst:
            E.append({"src": src, "dst": dst, "type": typ, "value": value, "unit": unit, "date": date, "source": source,
                      "evidence": evidence, "confidence": confidence, "attrs": "; ".join(f"{k}={v}" for k, v in attrs.items() if v)})

    snaps = sorted((b / "issuer_snapshots").glob("*/issuers.csv"))
    snap = snaps[-1].parent if snaps else None
    hd = read(b / "histdata" / "derived" / "issuers.csv")
    sector = {}
    if len(hd):
        sector = {r.ticker: r.sector_en or r.sector_fr for r in hd.itertuples()}
    if snap:
        iss = read(snap / "issuers.csv")
        for r in iss.itertuples():
            if r.isin:
                ids.add(r.isin, r.company_name, "listed", ticker=r.ticker, sector=sector.get(r.ticker, r.sector),
                        rne_iu=ids.listed_iu.get(r.isin, ""), rne_id_page=r.rne_id)
        tag = f"issuer page snapshot {snap.name}"
        for r in read(snap / "shareholders.csv").itertuples():
            if r.is_residual in ("True", "1") or re.search(r"(?i)public|less than|moins de|autres|other|flottant", r.shareholder):
                continue
            src = ids.company(r.shareholder, r.holder_security_id, maybe_person=True)
            edge(src, r.isin, "shareholder_of", r.pct, "% capital", r.as_of, "issuer_snapshots/shareholders.csv", tag, "reported",
                 shares=r.shares)
        for r in read(snap / "board.csv").itertuples():
            src = ids.company(r.member, r.member_security_id, person_hint=r.member_kind == "person")
            edge(src, r.isin, "board_member_of", "", "", r.as_of, "issuer_snapshots/board.csv", tag, "reported", role=r.role,
                 represented_by=r.represented_by, term=r.term)
            if r.on_behalf_of:
                edge(ids.company(r.on_behalf_of, r.behalf_security_id), r.isin, "board_seat_for", "", "", r.as_of,
                     "issuer_snapshots/board.csv", tag, "reported", member=r.member)
        for r in read(snap / "auditors.csv").itertuples():
            firm = re.split(r"(?i)\s+(?:represented by|représenté[e]? par)\s+", r.auditor)[0]
            firm = re.sub(r"(?i)^(?:accounting firm|cabinet|the firm|firm)\s*[-:]?\s*", "", firm).strip(" -")
            edge(ids.company(firm), r.isin, "auditor_of", "", "", snap.name, "issuer_snapshots/auditors.csv", tag, "reported",
                 term=r.term, text=r.auditor)

    thr = read(b / "threshold_declarations.csv")
    if len(thr):
        thr = thr[thr.same_as == ""]
        for r in thr.itertuples():
            if not r.declarant or not (r.target_security_id or r.target):
                continue
            dst = ids.company(r.target, r.target_security_id)
            edge(ids.company(r.declarant, maybe_person=True), dst, "threshold_crossing", r.after_total_pct, "% capital after",
                 r.crossing_date_iso or r.listing_date, "threshold_declarations.csv", r.url or r.file or r.notice_id,
                 "parsed", direction=r.direction, thresholds=r.thresholds, operation=r.operation[:120])
        conc = read(b / "threshold_concert.csv")
        if len(conc):
            by_file = {r.file: r for r in thr.itertuples() if r.file}
            for c in conc.itertuples():
                t = by_file.get(c.file)
                if t is None or not t.declarant:
                    continue
                edge(ids.company(c.party, maybe_person=True), ids.company(t.declarant, maybe_person=True), "acts_in_concert_with", c.pct, "% capital",
                     t.crossing_date_iso or t.listing_date, "threshold_concert.csv", c.file, "parsed",
                     target=t.target_security_id or t.target)
    ins = read(b / "insider_declarations.csv")
    for r in ins.itertuples():
        if not r.declarant or not r.issuer_security_id:
            continue
        src = ids.company(r.declarant, maybe_person=not r.declarant_rc)
        if r.declarant_rc and src.startswith("ORG:"):
            ids.nodes[src]["rc"] = r.declarant_rc
        edge(src, r.issuer_security_id, "insider_of", "", "", r.listing_date, "insider_declarations.csv", r.url or r.file,
             "parsed", link=r.link[:120], function=r.declarant_function)
        m = re.search(r"(?i)filiale\s+(?:du\s+groupe\s+|de\s+(?:la\s+)?(?:soci[ée]t[ée]\s+)?|d['’]\s*)([^,;.()]{3,60})", r.link)
        if m:
            parent = ids.company(m.group(1).strip())
            edge(src, parent, "subsidiary_of", "", "", r.listing_date, "insider_declarations.csv", r.url or r.file, "parsed",
                 link=r.link[:120])

    fh = read(out / "cmf" / "fund_holdings.csv")
    if len(fh) and extra is not None:
        # every statement of a fund (year-end or quarter) lists its whole portfolio -> holding spells (edge_periods)
        h = fh[(fh.fund != "") & fh.statement_date.str.match(r"\d{4}-\d{2}-\d{2}")]
        cov = {}
        obs = []
        for typ, sec, col in (("fund_holds", "shares", "security_id"), ("fund_lends_to", "bonds", "bond_issuer_security_id")):
            x = h[h.section == sec]
            for fund, g in x.groupby("fund"):
                fid = "FUND:" + key(fund)
                size = g.groupby("statement_date").size()
                # a statement much shorter than the fund's usual one was read only in part: not evidence of a sale
                cov[(fid, typ)] = sorted(size[size >= 0.7 * size.median()].index)
                y = g[g[col] != ""]
                for sid, d in set(zip(y[col], y.statement_date)):
                    obs.append((fid, sid, typ, d))
        extra["fund_obs"] = pd.DataFrame(obs, columns=["src", "dst", "type", "d"])
        extra["fund_cov"] = cov
    if len(fh):
        fh = fh[fh.statement_date.str.endswith("12-31") & (fh.fund != "")]
        last = fh.groupby("fund").statement_date.max().to_dict()
        fh = fh[fh.statement_date == fh.fund.map(last)]
        for (fund, sid, dt), g in fh[(fh.section == "shares") & (fh.security_id != "") & (fh.price_check != "0")].groupby(
                ["fund", "security_id", "statement_date"]):
            fid = ids.add("FUND:" + key(fund), fund, "fund")
            v = pd.to_numeric(g.value, errors="coerce").sum()
            edge(fid, ids.company("", sid), "fund_holds", round(v, 3), "TND", dt, "cmf/fund_holdings.csv", g.bulletin.iloc[0],
                 "parsed", pct_net_assets=g.pct_net_assets.iloc[0], quantity=g.quantity.iloc[0])
        for (fund, sid, dt), g in fh[(fh.section == "bonds") & (fh.bond_issuer_security_id != "")].groupby(
                ["fund", "bond_issuer_security_id", "statement_date"]):
            fid = ids.add("FUND:" + key(fund), fund, "fund")
            v = pd.to_numeric(g.value, errors="coerce").sum()
            edge(fid, ids.company("", sid), "fund_lends_to", round(v, 3), "TND", dt, "cmf/fund_holdings.csv", g.bulletin.iloc[0],
                 "name_matched", bonds="; ".join(g.name.head(4)))

    nm = read(out / "jort" / "notice_matches.csv")
    if len(nm):
        c = nm[(nm.role == "creditor") & (nm.notice_iu != "")]
        for (eid, iu), g in c.groupby(["entity_id", "notice_iu"]):
            src = ids.company(g.entity_name.iloc[0], eid if eid.startswith("TN") else "")
            dst = ids.add("RNE:" + iu, g.notice_company.iloc[0], "company", rne_iu=iu)
            edge(src, dst, "creditor_in_court", len(g), "notices", g.published.max(), "jort/notice_matches.csv",
                 ";".join(g.notice_id.head(3)), "name_matched", first=g.published.min())

    gl, gr = read(out / "gleif" / "entities.csv"), read(out / "gleif" / "relationships.csv")
    if len(gl) and len(gr):
        from ownership.collector.scrapers.bvmt_link import Resolver
        res = Resolver(out)
        iu2isin = {v: k for k, v in ids.listed_iu.items() if k.startswith("TN")}
        ent = gl.set_index("lei")
        exc = read(out / "gleif" / "exceptions.csv")
        exc = exc[exc.level == "direct"].set_index("lei").reason.to_dict() if len(exc) else {}

        def gnode(lei):
            if lei not in ent.index:
                return ""
            r = ent.loc[lei]
            iu = r.registered_as.strip().upper() if r.country == "TN" and re.fullmatch(r"\d{7}[A-Z]", r.registered_as.strip().upper()) else ""
            sid = iu2isin.get(iu, "")
            if not sid and r.country == "TN":
                isin, s, how, score = res.resolve_strict(r["name"])
                # plain name matches need 0.95: "Compagnie Mediterraneenne d Assurances et de Reassurances (COMAR)"
                # scores 0.92 against ASTREE "Compagnie d'Assurances et de Reassurances"
                ok = (how == "name" and score >= 0.95) or (how != "name" and score >= 0.9)
                sid = s if s.startswith("TN") and ok else ""
            attrs = dict(lei=lei, country=r.country, gleif_parent_exception=exc.get(lei, ""))
            if sid:
                return ids.add(ids.company(r["name"], sid), r["name"], "listed", **attrs, rne_iu=iu)
            if iu:
                return ids.add("RNE:" + iu, r["name"], "company", rne_iu=iu, **attrs)
            return ids.add("LEI:" + lei, r["name"], "company", **attrs)

        direct = {(x.child_lei, x.parent_lei) for x in gr.itertuples() if x.level == "direct"}
        for x in gr.itertuples():
            if x.level == "ultimate" and any(c == x.child_lei and p == x.parent_lei for c, p in direct):
                continue                                   # same parent at both levels: one edge
            edge(gnode(x.child_lei), gnode(x.parent_lei), "subsidiary_of", "", "", x.relationship_period.split("..")[0],
                 "gleif/relationships.csv", f"LEI {x.child_lei} -> {x.parent_lei}", "reported", level=x.level,
                 status=x.status, validation=x.validation)
        for lei, reason in exc.items():                   # Tunisian entities with no consolidating parent: say why
            if lei in ent.index and ent.loc[lei].country == "TN":
                gnode(lei)

    llm_edges(out, ids, edge)
    llm_edges(out, ids, edge, "llm_reports/relations_all.csv", report_hints(out))

    st = read(out / "jort" / "company_status_jort.csv")
    if len(st):
        s = st.set_index("unique_id")
        for n in ids.nodes.values():
            iu = n.get("rne_iu", "")
            if iu and iu in s.index:
                r = s.loc[iu]
                n.update(rne_name=r.rne_name, rne_creation_year=r.rne_creation_year, jort_first=r.first_notice,
                         jort_last=r.last_notice, closure_stage=r.closure_stage, closure_date=r.closure_stage_date,
                         insolvency_date=r.insolvency_first_date)
                # notice matches name some companies only by their legal form ("anonyme") or not at all -> registry name
                if (not n.get("name") or str(n["name"]).strip().lower() in GENERIC_NODE_NAMES) and isinstance(r.rne_name, str) \
                        and r.rne_name.strip():
                    n["name"] = r.rne_name.strip()
    # RNE detail records fetched by the user's scraper (scrapers/rne_details.py): état, legal form, activity, town, closed;
    # only where the registry name fits the node's name (targets.csv name_ok)
    det, tg = read(out / "rne" / "company_details.csv"), read(out / "rne" / "targets.csv")
    if len(det) and len(tg):
        ok = {r.node_id: r.identifiantUnique for r in tg.itertuples() if r.name_ok == "True"}
        d = det.set_index("identifiantUnique")
        for nid, iu in ok.items():
            if nid in ids.nodes and iu in d.index:
                x = d.loc[iu]
                ids.nodes[nid].update(rne_state=x.etat, rne_legal_form=x.legal_form, rne_activity=x.activity[:120],
                                      rne_city=x.city, rne_closed=x.closed)
    # one node per company: the same company written several ways (scrapers/graph_merge.py; audit in merged_nodes.csv)
    from ownership.collector.scrapers.bvmt_link import Resolver
    res = Resolver(out)
    merged = merge_nodes(ids.nodes, E, res.alias, res.ticker)
    if extra is not None:
        extra["merged"] = merged
    # node names that carry an identity-card / register number ("titulaire de la CIN …", "une société titulaire de la CIN
    # n°…", a register number alone): the registry name when known, else the name without the number (personal data)
    for n in ids.nodes.values():
        nm = str(n.get("name") or "")
        if ID_IN_NAME.search(nm):
            clean = ID_IN_NAME.sub("", nm).strip(" ,;:-")
            n["name"] = (str(n.get("rne_name") or "").strip() or (clean if re.search(r"[A-Za-z]{3}", clean) else "")
                         or n["node_id"].split(":", 1)[0].lower() + " (name withheld)")
    nodes = pd.DataFrame(ids.nodes.values())
    edges = pd.DataFrame(E)
    return nodes, edges


ID_IN_NAME = re.compile(r"(?i)(?:\b(?:une soci[ée]t[ée] )?titulaire de (?:la )?c\.?i\.?n\.?.*$|\bc\.?i\.?n\.?\s*(?:n\s*°|no)?\s*\d{6,}.*$"
                        r"|\b(?:inscrite? )?(?:au registre de commerce )?sous le n\s*°?\s*[A-Z]?\d{6,}.*$|^[A-Z]\d{9,}$|\b\d{8}\b)")


GENERIC_NODE_NAMES = {"anonyme", "sarl", "suarl", "sa", "societe", "société"}

# court-appointed officers come as director_of from the LLM (labelling rule); the same professionals serve many insolvent
# companies -> own edge kind, never a board interlock
COURT_ROLE = re.compile(r"(?i)liquidat|mandataire|administrateur judiciaire|syndic|curateur|séquestre|sequestre|juge")
LLM_TYPES = {"director_of": "board_member_of"}


def report_hints(out: Path) -> dict:
    """Company reports: document id -> the reporting company's name as filed ("BNA", "TPR"), from the report queue."""
    p = out / "llm_reports" / "report_queue.jsonl.gz"
    if not p.exists():
        return {}
    import gzip
    import json
    with gzip.open(p, "rt", encoding="utf-8") as fh:
        # file-name codes left in the hint ("ASSURANCES BIAT-EFD31122022", "STIP EF31122025", "EFD TOUR KHALEF31122025")
        return {x["doc"]: re.sub(r"(?i)^EF[DCI]?\s+|[-_ ]?EF[DCI]?\s*\d{4,8}$|\d{6,8}$", "", (x.get("company_hint") or "").strip()).strip()
                for x in map(json.loads, fh)}


def llm_edges(out: Path, ids: Ids, edge, rel_file: str = "llm_full/relations_all.csv", hints: dict | None = None) -> None:
    """Checked LLM links (extract/import_llm.py -> relations_all.csv) of the JORT notices (llm_full/) or of the company
    reports (llm_reports/: statements' notes, auditors' special reports, management / post-AGM reports) -> edges, source
    = that file, confidence llm_checked. Companies: listed share when the registry id is a listed issuer's or the name
    resolves strictly; else RNE:<IU> when the notice prints the id; else the usual name ids. Names of 1-3 letters are
    not resolved (abbreviations local to a notice) except, in a report, the reporting company's own ("BNA", "TPR")."""
    hints = hints or {}
    rel = read(out / rel_file)
    if not len(rel):
        return
    from ownership.collector.scrapers.bvmt_link import Resolver
    res = Resolver(out)
    iu2isin = {v: k for k, v in ids.listed_iu.items() if k.startswith("TN")}
    memo = {}
    own_sid = {}

    def node(name, kind, iu, hint="", acronym_ok=True):
        name = clean_name(name)
        if not name:
            return ""
        if kind != "person":                          # "Société ATD SICAR" = "ATD SICAR"
            name = re.sub(r"(?i)^(?:la\s+)?(?:soci[ée]t[ée]|st[ée]\.?)\s+(?=\S{2})", "", name or "").strip(" «»\"'")
        # the reporting company's own short name, also as "Groupe STB" / "STB group" / "le groupe BIAT" in its scope tables
        bare_group = re.sub(r"(?i)^(?:le\s+)?groupe?\s+|\s+group[e]?$", "", (name or "").strip())
        own = bool(hint) and (key(name) == key(hint) or key(bare_group) == key(hint)
                              or canon(bare_group) == canon(hint) != "")      # "Groupe S.F.B.T." in SFBT's report
        if hint and not own and kind != "person" and bare_group != (name or "").strip() and len(key(bare_group)) >= 4:
            # "GROUPE BANQUE DE TUNISIE" in BT's report: the group named by the reporter's full name
            gs, hs = res.resolve_strict(bare_group), own_sid.setdefault(hint, res.resolve_strict(hint))
            ok = lambda r: r[1].startswith("TN") and r[2] != "rejected_strict" and r[3] >= 0.9
            own = ok(gs) and ok(hs) and gs[1] == hs[1]
        if own and kind != "person":
            name = hint if key(name) != key(hint) else name
        k = (name, kind, iu, own, acronym_ok)
        if k in memo:
            return memo[k]
        if kind == "person" and any(rx.search(name or "") for rx, _ in AUDIT_NETWORK):
            n = ids.company(name)                     # an audit firm the model typed as a person
        elif kind == "person":
            n = ids.company(name, person_hint=True)
        elif iu and iu in iu2isin:
            n = ids.company(name, iu2isin[iu])
        else:
            # names of 1-3 letters are abbreviations local to the notice ("AB" = Arab Bank there, the ticker AB = Amen Bank)
            # bracketed abbreviations too: "Arab Bank Plc (AB)" matched the ticker AB through the brackets
            bare = re.sub(r"\s*[(«\[][^)»\]]{1,12}(?:[)»\]]|$)\s*", " ", name).strip() or name   # "TOTAL SECURITY «STS"
            # a group's scope table names its subsidiaries by their own initials ("SITS" in Poulina's = not the listed SITS)
            short = not acronym_ok and not own and re.fullmatch(r"[A-Z0-9.&-]{2,6}", bare.replace(" ", ""))
            isin, sid, how, score = (res.resolve_strict(bare) if (len(key(bare)) >= 4 or own) and not short
                                     else ("", "", "", 0))
            good = sid.startswith("TN") and ((how == "name" and score >= 0.95) or (how not in ("name", "rejected_strict") and score >= 0.9))
            if good:
                n = ids.company(name, sid)
            elif iu:
                n = ids.add("RNE:" + iu, name, "company", rne_iu=iu)
            else:
                n = ids.company(name)
        memo[k] = n
        return n

    items = report_items(out) if hints else {}
    for r in rel.itertuples():
        hint = hints.get(r.notice_id, "")
        extra = {}
        if hints:                                     # company reports: period / topic / reporting company (edge_periods)
            it = items.get(r.notice_id + "#" + r.pieces.split(";")[0], ("", "", ""))
            extra = dict(period=it[1], topic=it[2].replace(",", "+"), reporter=node(hint, "company", "", hint) if hint else "")
        elif r.relation in ("director_of", "auditor_of") and r.action in ("appointed", "renewed"):
            extra = dict(term_end=term_end(r.quote, r.date or r.published))
        src = node(r.subject, r.subject_kind, r.subject_rne_iu, hint, acronym_ok=not (hints and r.relation == "subsidiary_of"))
        dst = node(r.object, r.object_kind, r.object_rne_iu, hint)
        typ = LLM_TYPES.get(r.relation, r.relation)
        if r.relation == "director_of" and COURT_ROLE.search(r.role or ""):
            typ = "court_officer_of"
        if r.relation == "related_party" and r.role == "market_service":
            typ = "market_service_for"
        value, unit = (r.pct, "% capital") if r.pct else ((r.amount_tnd, "TND") if r.amount_tnd else ("", ""))
        edge(src, dst, typ, value, unit, r.date or r.published, rel_file, r.notice_id, "llm_checked",
             action=r.action, role=r.role, shares=r.shares, counterparty=r.counterparty, published=r.published,
             quote=(r.quote or "")[:160].replace(";", ","), src_name=(r.subject or "").replace(";", ","),
             dst_name=(r.object or "").replace(";", ","), **extra)
        if r.relation == "director_of" and r.on_behalf_of and typ == "board_member_of":
            edge(node(r.on_behalf_of, "company", "", hint), dst, "board_seat_for", "", "", r.date or r.published,
                 rel_file, r.notice_id, "llm_checked", member=r.subject, action=r.action)


def listed_pairs(nodes: pd.DataFrame, edges: pd.DataFrame, periods: pd.DataFrame | None = None) -> pd.DataFrame:
    """Listed company pairs linked directly (one holds / sits on the board of the other) or through a shared holder,
    board member or concert group -> listed_links.csv (one row per pair and link kind, with the intermediaries).
    Shared links carry a_period / b_period (dates of the tie on each side) and overlap (1 = at the same time; 0 = e.g. chairman
    of one in 2011, board member of the other in 2025). Periods come from edge_periods.csv (valid from / to of each spell;
    an open spell runs to last_seen + 1 year, or to today when its status is current); without them, first .. last dated
    edge + 3 years. Direct links carry from / to / status of their relationship."""
    span = {}
    if periods is not None and len(periods):
        p = periods
        open_end = (pd.to_datetime(p.last_seen, errors="coerce") + pd.DateOffset(years=1)).dt.strftime("%Y-%m-%d")
        end = p["to"].where(p["to"] != "", open_end.where(p.status != "current", "9999-12-31"))
        tmp = p.assign(_end=end)
        g = tmp.groupby(["src", "dst", "type"])
        span = {k: (a, b, st) for k, a, b, st in zip(g.size().index, g["from"].min(), g["_end"].max(),
                                                      g.status.agg(lambda x: "current" if (x == "current").any() else x.iloc[-1]))}
    listed = set(nodes[nodes.kind == "listed"].node_id)
    rows = []
    edges = edges[~edges["attrs"].fillna("").str.contains(r"(?:^|; )action=(?:sold|ended|proposed)(?:;|$)")]  # past / proposed links
    # business ties from the annual reports (2026-11-14): supply, loans, guarantees, related-party agreements between two
    # listed companies are direct links too (contagion paths). Court claims (creditor_in_court: rule-based name matching)
    # and market services (brokers / registrars of an offering) are left out.
    direct = edges[edges.type.isin(["shareholder_of", "board_member_of", "board_seat_for", "threshold_crossing", "subsidiary_of",
                                    "supplier_of", "lender_to", "guarantor_of", "related_party", "creditor_of",
                                    "business_leased_to", "business_sold_to", "absorbed_by"])
                   & edges.src.isin(listed) & edges.dst.isin(listed)]
    for r in direct.itertuples():
        a0, a1, st = span.get((r.src, r.dst, r.type), ("", "", ""))
        rows.append({"a": r.src, "b": r.dst, "link": "direct_" + r.type, "via": "", "value": r.value, "date": r.date,
                     "a_period": f"{a0[:7]}..{'' if a1 >= '9999' else a1[:7]}" if a0 else "", "status": st})
    for typ, kind in (("shareholder_of", "shared_shareholder"), ("board_member_of", "shared_board_member"),
                      ("board_seat_for", "shared_board_seat_holder"), ("auditor_of", "shared_auditor"),
                      ("fund_lends_to", "shared_bond_fund")):
        e = edges[(edges.type == typ) & edges.dst.isin(listed)]
        if typ == "fund_lends_to":
            continue                                  # every big fund lends to many issuers: not informative per pair
        networks = {"ORG:" + org_key(key(n)) for _, n in AUDIT_NETWORK}
        for via, g in e.groupby("src"):
            ds = sorted(set(g.dst))
            if typ == "auditor_of" and via in networks:
                continue                              # international networks (BDO, Grant Thornton…): many partners, says nothing
            if len(ds) < 2 or len(ds) > (SHARED_AUDITOR_MAX if typ == "auditor_of" else 15):   # very common intermediaries
                continue
            # period of the tie on each side (edge_periods); overlap = same time
            dt = pd.to_datetime(g.date.astype(str).str[:10], errors="coerce")
            per = {}
            for d in ds:
                if (via, d, typ) in span:
                    x0, x1, _ = span[(via, d, typ)]
                    per[d] = (pd.to_datetime(x0, errors="coerce"), pd.to_datetime(min(x1, "2262-01-01"), errors="coerce"))
                else:
                    per[d] = (dt[g.dst == d].min(), dt[g.dst == d].max() + pd.DateOffset(years=3))
            for i in range(len(ds)):
                for j in range(i + 1, len(ds)):
                    (a0, a1), (b0, b1) = per[ds[i]], per[ds[j]]
                    ov = "" if pd.isna(a0) or pd.isna(b0) or pd.isna(a1) or pd.isna(b1) else int(a0 <= b1 and b0 <= a1)
                    fmt = lambda x, y: "" if pd.isna(x) else f"{x:%Y-%m}..{'' if pd.isna(y) or y.year > 2200 else f'{y:%Y-%m}'}"
                    rows.append({"a": ds[i], "b": ds[j], "link": kind, "via": via, "value": "", "date": g.date.max(),
                                 "a_period": fmt(a0, a1), "b_period": fmt(b0, b1), "overlap": ov})
    d = pd.DataFrame(rows)
    if len(d):
        name = nodes.set_index("node_id").name.to_dict()
        d["a_name"], d["b_name"], d["via_name"] = d.a.map(name), d.b.map(name), d.via.map(name).fillna("")
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="raw")
    a = ap.parse_args()
    out = Path(a.out)
    extra = {}
    nodes, edges = build(out, extra)
    g = out / "graph"
    g.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(extra.get("merged", []), columns=["from_id", "from_name", "to_id", "to_name", "rule", "canon", "evidence",
                                                   "edges_moved"]).to_csv(g / "merged_nodes.csv", index=False)
    periods, plines = build_periods(edges, nodes, extra, out)
    periods.to_csv(g / "edge_periods.csv", index=False)
    edges = annotate(edges, periods)
    nodes.to_csv(g / "nodes.csv", index=False)
    edges.to_csv(g / "edges.csv", index=False)
    lines = [f"nodes {len(nodes)}: " + str(dict(Counter(nodes.kind))), f"edges {len(edges)}:"]
    for t, x in edges.groupby("type"):
        lines.append(f"  {t:22} {len(x):6}  src kinds {dict(Counter(x.src.str.split(':').str[0].where(x.src.str.contains(':'), 'ISIN')))}")
    deg = Counter(edges.src) + Counter(edges.dst)
    lines.append("most connected: " + "; ".join(f"{nodes.set_index('node_id').name.get(k, k)} ({v})" for k, v in deg.most_common(15)))
    lines += plines
    lp = listed_pairs(nodes, edges, periods)
    lp.to_csv(g / "listed_links.csv", index=False)
    if len(lp):
        pairs = lp.assign(p=["|".join(sorted(x)) for x in zip(lp.a, lp.b)]).drop_duplicates(["p", "link"])   # A-B = B-A
        lines.append(f"listed_links.csv: {pairs.p.nunique()} listed pairs linked; by kind {dict(Counter(pairs.link))}")
    (g / "graph_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    from ownership.collector.scrapers.graph_versions import after_build
    after_build(out)                               # dated copy of this graph (graph/versions/), older ones archived


if __name__ == "__main__":
    main()
