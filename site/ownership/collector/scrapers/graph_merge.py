"""One node per company: names that are the same company written differently are merged after the graph is built
(scrapers/graph_tables.py build -> merge_nodes), and sentence fragments taken as names are cleaned (clean_name).

Rules (each merge is written to <out>/graph/merged_nodes.csv with its rule and evidence):
  same_name    same canonical name (accents, case, punctuation, "Société" / "SA" / "La", dotted acronyms "S.P.D.I.T" =
               "SPDIT", file codes "COMAR EF2019") -> one node. A cluster with two different registry ids / ISINs is left
               alone (namesakes: two companies can be registered with the same name). Merging into a listed / issuer node
               under a short acronym (one word of <= 6 letters) needs evidence like listed_alias (a group's scope table
               names its own subsidiaries by their initials: "SITS" in Poulina's accounts is not the listed SITS).
  listed_alias a name that is a listed (or bond-issuing) company's ticker or name, also with BANK / BANQUE / TUNISIE / SA
               around it ("BNA BANK", "SAH Tunisie SA", "BTE"), merged only when the two nodes share links (same kind,
               same other company, same direction): >= 1, >= 2 for names of 3 letters or less. "Groupe X" / "X Group" with X
               exactly a listed company's name or ticker of 4+ letters = that company, no shared link needed ("GROUPE SFBT";
               "Groupe Attijari" is not "ATTIJARI BANK" and stays apart).
  reviewed     a short list read by hand (ALIASES): the State's names, COMAR's, BTK's, a typo (ENNAKAL), Banque de
               l'Habitat = BH, Zitouna.
Persons and funds are never merged here (persons are names only: merging would join namesakes).
"""
from __future__ import annotations

import re
from collections import defaultdict

from ownership.collector.scrapers.bvmt_pricehist import key

LEGAL = {"SA", "SARL", "SUARL", "SAS", "STE", "STES", "SOCIETE", "LA", "LE", "LES", "L", "D", "DE", "DES", "DU", "ET", "CIE",
         "COMPANY", "CO", "THE", "SPA"}
DECOR = {"BANK", "BANQUE", "TUNISIE", "SA"}          # around a listed company's own name: "BNA BANK", "SAH TUNISIE SA"
GENERIC = {"SERVICE", "SERVICES", "ADMINISTRATEURS", "ACTIONNAIRES", "PUBLIC", "BANQUE", "BANK", "GROUPE", "GROUP", "HOLDING",
           "FONDS", "AUDIT", "SCI", "SICAR", "SICAV", "SICAF", "FCP", "FCPR", "ETAT", "STATE", "PERSONNEL", "DIVERS",
           "FILIALE", "FILIALES", "SOCIETES", "ENTREPRISE", "COMMERCE", "INDUSTRIE", "IMMOBILIERE", "INVEST", "CAPITAL",
           "MANAGEMENT", "CONSEIL", "AUDIT CONSEIL", "CONSEIL AUDIT", "ASSURANCES", "LEASING", "FINANCE", "TRADING",
           "INTERNATIONAL", "DISTRIBUTION", "PROMOTION", "DEVELOPPEMENT"}
STATE_ISIN = "TN0008000697"
# canonical name -> node id, read by hand (2026-11-17) on the links of each name
ALIASES = {
    **{k: STATE_ISIN for k in ("ETAT TUNISIEN", "ETAT", "STATE", "TUNISIAN STATE", "TUNISIAN GOVERNMENT", "GOUVERNEMENT TUNISIEN",
                               "REPUBLIQUE TUNISIENNE", "STATE OF TUNISIA", "ETAT TUNISIE", "MINISTERE FINANCES ETAT TUNISIEN",
                               "TUNISIAN STATE MINISTRY OF FINANCE")},
    **{k: "RNE:301L" for k in ("COMAR", "ASSURANCES COMAR", "ASSURANCE COMAR", "COMAR INSURANCE", "COMAR ASSURANCES",
                               "COMPAGNIE MEDITERRANEENNE ASSURANCES REASSURANCES",
                               "COMPAGNIE MEDITERRANEENNE ASSURANCES REASSURANCES COMAR")},
    **{k: "TN0004620142" for k in ("BTK", "BTK BANK", "BANQUE TUNISO KOWEITIENNE", "BANQUE TUNISO KOWEITIENNE BTK",
                                   "RNE:12357S")},
    "ENNAKAL AUTOMOBILES": "TN0007410012",
    "BANQUE HABITAT": "TN0001900604", "GROUPE BANQUE HABITAT": "TN0001900604",
    "ZITOUNA BANQUE": "RNE:1120822H", "BANQUE ZITOUNA": "RNE:1120822H",
    "CGD": "ORG:COMPAGNIE GERVAIS DANONE",
}
HARD = re.compile(r"^(?:TN|RNE:|LEI:|NAME:)")          # registry ids / ISINs: two different ones = two companies


def canon(name: str) -> str:
    """Canonical company name: key() words, single letters joined into acronyms ("S P D I T" -> SPDIT), legal forms and
    file codes ("EF2019", "EFD31122022") dropped; word order kept ("Conseil et Audit" != "Audit et Conseil")."""
    out, acr = [], ""
    for x in key(name).split() + [""]:
        if len(x) == 1 and x.isalpha() and (acr or x not in ("L", "D")):    # "L ETAT", "D INVESTISSEMENT" are words
            acr += x
            continue
        if acr:
            out.append(acr)
            acr = ""
        if x:
            out.append(x)
    return " ".join(x for x in out if x not in LEGAL and not re.fullmatch(r"EF[DCI]?\d{4,8}|\d{6,8}", x))


# sentence fragments the model or a form parser took as a name
CUT = re.compile(r"(?i)\s*(?:\(\s*\d+\s+si[eè]ges?\s*\)|\s+\d+(?:[.,]\d+)?\s*%.*$|,?\s+qui\s+(?:d[ée]tient|est|a)\b.*$"
                 r"|\s*[-–]\s*franchissement\b.*$|,?\s+(?:soci[ée]t[ée]\s+)?(?:d.expertise comptable\s+)?inscrite?\s+au\s+"
                 r"(?:tableau|registre)\b.*$|,?\s+repr[ée]sent[ée]e?\s+par\b.*$|\s*[-–]\s*membre de\b.*$"
                 r"|,?\s+repr[ée]sentant\s+(?:de|du|d.)\s.*$)")
LEAD = re.compile(r"(?i)^(?:represented by|le cabinet|la soci[ée]t[ée]|cabinet|autres services financiers\s*\d*)\s+")
JUNK = re.compile(r"(?i)^(?:(?:les?\s+)?(?:autres?|divers(?:es)?|personnel)\b(?!\s+services\s+financiers\s+\S)|d.expertise comptable|inscrite?\b|anonyme\b|sa au capital|international soci[ée]t[ée]|"
                  r"repr[ée]sentant de l.etat|representing minority|son repr[ée]sentant|nouveau repr[ée]sentant|"
                  r"(?:bureau )?de repr[ée]sentation de|divers porteurs|opcvms? d[ée]tenant|autres actionnaires|"
                  r"journal officiel|(?:les?\s+)?(?:actionnaires?\s+)?(?:petits?\s+porteurs|actionnaires?\s+minoritaires|minoritaires|minority\s+"
                  r"shareholders|personnes?\s+(?:physiques|morales)|(?:le\s+)?public|flottant|free\s+float)\b)|\bau capital "
                  r"(?:social )?de\b|^(?:la\s+|une\s+)?(?:soci[ée]t[ée]|st[ée]|sa|sarl|entreprise|filiale|groupe)\.?$")


def clean_name(name: str) -> str:
    """Name without the clause glued to it ("UFH qui détient 78% de …" -> "UFH", "Cabinet Horwath ACF représenté par …" ->
    "Horwath ACF", "Assurances COMAR (2 sièges)" -> "Assurances COMAR"); "" when it is no name at all ("d'expertise
    comptable inscrite au tableau …", "Autres actionnaires détenant moins de 5%", "SA au capital de …")."""
    s = " ".join(str(name or "").split())
    if JUNK.search(s):
        return ""
    s = LEAD.sub("", CUT.sub("", s)).strip(" ,;:-–«»\"'")
    return "" if JUNK.search(s) or not re.search(r"[A-Za-z؀-ۿ]{2}", s) else s


HONORIFIC = re.compile(r"^(?:(?:mr|mrs|ms|mme|mlle|melle|monsieur|madame|dr|me|m)\b\.?\s*)+", re.I)


def person_name(name: str) -> str:
    """'Mr.Karim BEN YEDDER' / 'M. Hédi ZERZERI' -> the name alone (ids already drop the title)."""
    return HONORIFIC.sub("", name or "").strip() or name


def _rank(nid: str, kind: str, deg: int):
    order = 0 if nid.startswith("TN") and kind in ("listed", "state") else 1 if nid.startswith("TN") else \
        2 if nid.startswith("RNE:") else 3 if nid.startswith(("LEI:", "NAME:")) else 4
    return (order, -deg, nid)


def merge_nodes(nodes: dict, edges: list, aliases_of: dict | None = None, tickers: dict | None = None):
    """nodes: node_id -> attrs (graph_tables Ids.nodes), edges: list of edge dicts (src, dst, type, attrs…), changed in
    place. aliases_of: listed / issuer id -> alias strings (bvmt_link.Resolver.alias), tickers: key(ticker) -> id.
    Returns rows for merged_nodes.csv."""
    deg = defaultdict(int)
    rel = defaultdict(set)                       # node -> {(type, other, direction)}
    for e in edges:
        deg[e["src"]] += 1
        deg[e["dst"]] += 1
        rel[e["src"]].add((e["type"], e["dst"], 1))
        rel[e["dst"]].add((e["type"], e["src"], 0))
    kind = {k: v.get("kind", "") for k, v in nodes.items()}
    name = {k: str(v.get("name") or "") for k, v in nodes.items()}
    target, why = {}, {}

    def shared(a, b):
        ra = {(t, o, d) for t, o, d in rel[a] if o != b}
        return len(ra & {(t, o, d) for t, o, d in rel[b] if o != a})

    def mergeable(nid):
        return kind.get(nid) not in ("person", "fund") and not nid.startswith(("PERSON:", "FUND:"))

    # reviewed list first
    for nid in nodes:
        if not mergeable(nid):
            continue
        c = canon(name[nid])
        to = ALIASES.get(nid) or ALIASES.get(c)
        if to and to != nid and to in nodes:
            target[nid], why[nid] = to, ("reviewed", c, "")
    # listed / issuer aliases (with shared links)
    alias_canon = defaultdict(set)
    for sid, al in (aliases_of or {}).items():
        if sid in nodes:
            for a in al:
                if canon(a):
                    alias_canon[canon(a)].add(sid)
    for t, sid in (tickers or {}).items():
        if sid in nodes and canon(t):
            alias_canon[canon(t)].add(sid)
    for nid in nodes:
        if nid in target or not mergeable(nid) or HARD.match(nid):
            continue
        c = canon(name[nid])
        bare = " ".join(w for w in c.split() if w not in DECOR) or c
        grp = re.sub(r"^GROUPE? |  ?GROUPE?$", "", c)          # "GROUPE SFBT", "SFBT GROUP" = the listed SFBT (its group)
        for form in dict.fromkeys((c, bare, grp)):
            sids = alias_canon.get(form, set())
            if len(sids) == 1:
                sid = next(iter(sids))
                need = 2 if len(form.replace(" ", "")) <= 3 else 0 if form == grp != c else 1
                s = shared(nid, sid)
                if s >= need:
                    target[nid], why[nid] = sid, ("listed_alias", form, f"{s} shared links")
                break
    # same canonical name
    groups = defaultdict(list)
    for nid in nodes:
        if mergeable(nid) and nid not in target:
            c = canon(name[nid])
            if c and c not in GENERIC and (len(c.split()) > 1 or len(c) >= 3):
                groups[c].append(nid)
    for c, g in groups.items():
        if len(g) < 2:
            continue
        hard = {x for x in g if HARD.match(x)}
        if len(hard) > 1:
            continue                                   # namesakes with their own registry ids
        head = min(g, key=lambda x: _rank(x, kind.get(x, ""), deg[x]))
        short = len(c.split()) == 1 and len(c) <= 6
        for x in g:
            if x == head:
                continue
            if short and HARD.match(head) and head.startswith("TN"):
                s = shared(x, head)
                if s < (2 if len(c) <= 3 else 1):
                    continue
                target[x], why[x] = head, ("same_name", c, f"{s} shared links")
            else:
                target[x], why[x] = head, ("same_name", c, "")

    def final(x, seen=()):
        while x in target and x not in seen:
            seen = seen + (x,)
            x = target[x]
        return x

    mapping = {x: final(x) for x in target}
    mapping = {x: y for x, y in mapping.items() if x != y}
    rows = [{"from_id": x, "from_name": name[x], "to_id": y, "to_name": name.get(y, ""), "rule": why[x][0], "canon": why[x][1],
             "evidence": why[x][2], "edges_moved": deg[x]} for x, y in sorted(mapping.items())]
    if not mapping:
        return rows
    ref = re.compile(r"((?:^|; )(?:reporter|target)=)([^;]+)")
    for e in edges:
        e["src"], e["dst"] = mapping.get(e["src"], e["src"]), mapping.get(e["dst"], e["dst"])
        if e.get("attrs") and ("reporter=" in e["attrs"] or "target=" in e["attrs"]):
            e["attrs"] = ref.sub(lambda m: m.group(1) + mapping.get(m.group(2), m.group(2)), e["attrs"])
    edges[:] = [e for e in edges if e["src"] != e["dst"]]
    for x, y in mapping.items():
        a, b = nodes.pop(x), nodes[y]
        for k, v in a.items():                         # keep what the surviving node lacks (registry id, closure dates…)
            if k not in ("node_id", "name", "kind") and v not in ("", None) and not b.get(k):
                b[k] = v
    return rows
