"""What the LLM extracts: links between companies / persons, each with an exact quote from the source.

One schema for every text source (JORT notices now; annual reports, management reports, post-AGM board lists later).
The relation names follow graph/edges.csv (scrapers/graph_tables.py). The labelling rules in GUIDE are the same text the
model gets and the rules the hand labels in extract/gold/ follow - change them together.
"""
from __future__ import annotations

RELATIONS = {
    "shareholder_of": "subject holds shares / parts of object (company). Incorporation subscribers, holders named in a "
                      "capital table, buyers in a share transfer, subscribers of a reserved capital increase.",
    "director_of": "subject is an officer or board member of object: administrateur, président, PDG, directeur général, "
                   "DGA, gérant, co-gérant, liquidateur, membre du directoire / conseil de surveillance, représentant permanent.",
    "auditor_of": "subject is the statutory auditor (commissaire aux comptes) of object.",
    "subsidiary_of": "subject is stated to be a subsidiary ('filiale de') of object.",
    "absorbed_by": "merger: subject (absorbed company) is absorbed by object (absorbing company).",
    "business_sold_to": "subject sells a business (fonds de commerce) to object.",
    "business_leased_to": "subject (owner) leases a business (location-gérance / gérance libre) to object.",
    "lender_to": "subject (bank, leasing or financial company) lends to object: loan, credit, mortgage, pledge in its favour.",
    "creditor_of": "subject has another claim on object (supplier claim, court distribution, debt converted).",
    "guarantor_of": "subject guarantees object's debt (caution, aval, garantie).",
    "supplier_of": "subject supplies goods or services to object (contracts, regulated agreements).",
    "related_party": "any other agreement between subject and object stated in the text.",
}
KINDS = ["company", "bank", "fund", "state", "person", "public", "other"]
ACTIONS = {
    "holds": "the text states the link as existing (or does not say it starts or ends)",
    "appointed": "the text appoints / elects / co-opts subject",
    "renewed": "the text renews subject's mandate",
    "ended": "the text ends the link: resignation, revocation, end of mandate, death",
    "acquired": "subject obtains shares (purchase, transfer, subscription)",
    "sold": "subject sells or gives up shares (use only when no buyer row can carry it)",
    "proposed": "only on a meeting agenda or a project, not yet decided",
}

# Every field is required (null when the text does not give it): with optional fields, constrained decoding lets most
# models skip role and date altogether (round 1, 2026-11-07: date filled on 0-27 % of matched links except gpt-oss / gemma4).
# quote first: the model copies the sentence, then fills the fields from it.
ITEM = {
    "quote": {"type": "string"},
    "subject": {"type": "string"},
    "subject_kind": {"type": "string", "enum": KINDS},
    "subject_id": {"type": ["string", "null"]},
    "relation": {"type": "string", "enum": list(RELATIONS)},
    "object": {"type": "string"},
    "object_kind": {"type": "string", "enum": KINDS},
    "object_id": {"type": ["string", "null"]},
    "action": {"type": "string", "enum": list(ACTIONS)},
    "role": {"type": ["string", "null"]},
    "on_behalf_of": {"type": ["string", "null"]},
    "counterparty": {"type": ["string", "null"]},
    "pct": {"type": ["number", "null"]},
    "shares": {"type": ["number", "null"]},
    "amount_tnd": {"type": ["number", "null"]},
    "date": {"type": ["string", "null"]},
}
SCHEMA = {
    "type": "object",
    "properties": {"relations": {"type": "array", "items": {"type": "object", "properties": ITEM, "required": list(ITEM)}}},
    "required": ["relations"],
}

GUIDE = """You extract links between companies (and the persons who own or run them) from ONE Tunisian legal text
(French). Return JSON {"relations": [...]}; one item per link. Only what the text states: no inference, no outside
knowledge. Return {"relations": []} when the text names no such link (most meeting convocations).

relation (subject -> object):
""" + "\n".join(f"- {k}: {v}" for k, v in RELATIONS.items()) + """

action:
""" + "\n".join(f"- {k}: {v}" for k, v in ACTIONS.items()) + """

Rules:
- Names exactly as printed, without titles (M., Mr, Mme, Monsieur, Madame, Maître). Persons: name only - never an
  address, ID card (CIN) number, birth date or nationality.
- subject_id / object_id: the company's registry number exactly as printed (identifiant unique, matricule fiscal / MF,
  or else registre de commerce / RC); null for persons and when not printed. The number printed in the notice header
  belongs to the header company: repeat it on EVERY item about that company.
- One person with two roles = two items (e.g. administrateur, then président directeur général).
- A company on a board: one item for the company (role administrateur) and one for its representative
  (role "représentant permanent", on_behalf_of = the company). Directors said to represent a shareholder
  ("représentant la STEG"): on_behalf_of = that shareholder.
- Share transfer: ONE item per buyer: subject = buyer, relation shareholder_of, object = the company whose shares are
  sold, action acquired, counterparty = seller, shares = number transferred to that buyer if stated. Several sellers
  or buyers: one item per (buyer, seller) pair. A seller that is a company in liquidation: counterparty = that company.
  NO separate item for the seller (it is the counterparty). A notice with several transfers: one item per transfer.
- Capital tables or incorporation subscriber lists: shareholder_of, action holds, shares and/or pct as printed.
- "représentée par son gérant / directeur général X": X director_of that company, action holds, role as printed.
  "représentée par X" without a title: nothing.
- Banks seizing or suing: lender_to if the debtor is a company. Private persons as debtors: nothing.
  Private persons as guarantors ("caution personnelle / solidaire / hypothécaire") or creditors (employees, heirs): nothing.
  A building, plot or "titre foncier" is never a party.
- Associations, unions, agricultural development groups (GDA, "groupement de développement agricole"), mutual societies,
  sports clubs, political parties: nothing, not even their président / trésorier / members.
- Lawyers, notaries, court clerks, tax offices, the bank holding a blocked subscription account: nothing.
- role: ALWAYS fill it for director_of and auditor_of; short, lower case, as printed ("administrateur", "président directeur général", "gérant", "commissaire aux
  comptes", "liquidateur", "location-gérance libre", "conversion de dette", "augmentation de capital réservée").
- pct = % of capital as a number (25,5 % -> 25.5). shares = count. amount_tnd = dinars (1.534.759 DT -> 1534759).
- date = YYYY-MM-DD of the act or decision (assembly, board meeting, contract, deed); if none, the date the link
  starts; else the registration date; null only when the text gives no date at all. Fill it on every item.
- quote: one sentence or line copied EXACTLY from the text that states the link (it is checked against the text).
- Long notices (boards of 10+ members, several transfers): list EVERY link, do not stop after the first ones."""


def notice_prompt(n: dict, max_chars: int = 12000) -> str:
    head = f"JORT annonces légales {n.get('year', '')}, notice {n.get('ref') or n.get('id')}"
    if n.get("published"):
        head += f", published {n['published']}"
    return f"{head}\nTEXT:\n{n['text'][:max_chars]}"


# ---- company reports (financial statements, auditors' special reports, management / post-AGM reports) ----------------
# Same schema and relation names; other rules: the text is a few pages of ONE company's report, its header names that
# company. Labels in extract/gold/report_gold_src.py follow these rules.
REPORT_GUIDE = """You extract links between companies (and the persons who own or run them) from a few pages of ONE Tunisian
company report (financial statements and their notes, auditors' special report, management report, general meeting
report; French, text extracted from PDF: table columns may be shifted). The first line [document: ...] names the reporting
company. Return JSON {"relations": [...]}; one item per link. Only what the pages state: no inference, no outside
knowledge. Return {"relations": []} when the pages name no such link (accounting policies, totals, figures only).

relation (subject -> object):
""" + "\n".join(f"- {k}: {v}" for k, v in RELATIONS.items()) + """

action:
""" + "\n".join(f"- {k}: {v}" for k, v in ACTIONS.items()) + """

Rules:
- The reporting company is often written "la Société", "notre société", "la Banque", "le Groupe" or by its initials:
  write its name as in the [document: ...] line (or its full name when the pages print it). Other names exactly as
  printed; when the pages give the full name of an abbreviation, write the full name.
- Equity holdings table (titres de participation, portefeuille d'investissement, filiales et participations): one item
  per company row: subject = the holder (the reporting company unless the table says otherwise), relation shareholder_of,
  object = the company held, action holds, pct = % of its capital held (not % of the portfolio), shares = number of
  shares held ONLY from a column headed "nombre d'actions / de titres" (gross value, provisions, net value and cost
  columns are amounts: never shares), amount_tnd = null. Rows that are funds (SICAV, FCP, FCPR), Treasury bills or
  bonds, category rows ("Parts dans les entreprises contrôlées", "Actions cotées") and total rows: nothing.
- Consolidation scope (périmètre de consolidation): one item per entity other than the parent: subject = the entity,
  relation subsidiary_of, object = the reporting group's parent company, pct = % of interest (else % of control),
  role = the method as printed ("intégration globale", "mise en équivalence"). The parent itself: nothing.
- Shareholder structure (répartition du capital, actionnariat): one item per named holder: subject = holder, relation
  shareholder_of, object = reporting company, action holds, pct, shares. "Public", "Divers", "Autres", "Flottant",
  "Personnes physiques" rows and category headings or subtotals ("Personnes morales", "Sociétés étrangères", "Sociétés
  tunisiennes privées", a group subtotal printed above its members): nothing.
- "Créée à l'initiative de X", "X est le promoteur / dépositaire / gestionnaire de": not a holding (no shareholder_of).
- "X est une filiale de Y", "Y détient n % du capital de X": subsidiary_of / shareholder_of with pct.
- Related-party note and auditors' special report (conventions réglementées, articles 200 / 475 du CSC, article 43 / 62):
  one item per agreement between two named companies (one is usually the reporting company):
  services, sub-contracting, maintenance, management fees, sales of goods -> supplier_of (subject = the company that
  provides / sells / receives the fee); brand or know-how royalties -> supplier_of, role "redevance de marque";
  loans, advances, current accounts, deposits -> lender_to (subject = the company that lends); guarantees -> guarantor_of
  (subject = the guarantor, object = the company whose debt is guaranteed, counterparty = the bank / lender); the
  company's own assets pledged to its bank (nantissement, hypothèque) -> lender_to, subject = the bank; dividends paid or
  received -> related_party, role "dividendes";
  leases of premises or equipment -> related_party, role "location" (subject = the lessor); share purchases or sales
  between them -> shareholder_of with action acquired / sold and counterparty; share buy-back or carrying agreements
  (rétrocession, portage) -> related_party, role "portage" or "rétrocession d'actions"; any other agreement ->
  related_party with a short role as printed. amount_tnd = the amount for the period as printed (in dinars; "en milliers
  de dinars" / KDT -> multiply by 1000); date = the agreement date if printed, else the period end.
- A list of the reporting company's related parties ("identification des parties liées", "les parties liées sont"):
  one related_party item per named company, subject = that company, object = reporting company, role "partie liée".
- Persons: only as board members / officers (director_of) and shareholders. Salaries, fees, bonuses, cars, loans or any
  amount paid to or by a named person: nothing (personal data). Never an address, ID number or birth date.
- Board composition (composition du conseil, liste des administrateurs): one director_of item per member of the
  reporting company's board (role as printed: président, administrateur, administrateur indépendant, représentant
  permanent with on_behalf_of = the company he represents), action holds unless the page appoints / renews him, date =
  the meeting date for a general meeting report, else the period end.
- Directors' mandates in other companies: one item per (director, other company): director_of, role as printed,
  action holds. Both: the member's seat on the reporting company's board AND each other mandate.
- Auditors who sign the report ("les commissaires aux comptes", "P/ <firm> <partner>"): auditor_of, subject = the audit
  FIRM (the partner's name only when no firm is printed), object = the reporting company.
- The same agreement printed twice in the pages (note and special report): one item.
- pct = number (98,54 -> 98.54). shares = count (14 674 942 -> 14674942). Thousands are often separated by spaces.
- date = YYYY-MM-DD: the period end of the report (from the [document: ...] line, e.g. 2015-12-31) unless the
  pages give the date of the act; null only when neither is known.
- quote: copied EXACTLY from the pages: a sentence, or for a table row the row's cells with " | " between them
  ("SOSTEM | 14 674 942 | 91,72"); it is checked against the text.
- List EVERY row / agreement of the pages, do not stop after the first ones."""


def report_prompt(n: dict, max_chars: int = 14000) -> str:
    return f"Company report, {n.get('kind', '')}, period {n.get('period') or '?'}\nTEXT:\n{n['text'][:max_chars]}"


REPORT_SOURCES = ("cmf_statement", "bvmt_filing")


def guide_for(n: dict) -> str:
    return REPORT_GUIDE if n.get("source") in REPORT_SOURCES else GUIDE


def prompt_for(n: dict, max_chars: int = 12000) -> str:
    return report_prompt(n, max(max_chars, 14000)) if n.get("source") in REPORT_SOURCES else notice_prompt(n, max_chars)
