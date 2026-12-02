"""Plain words for the codes in the data (kinds of link, of company, of publication, shock causes...), for the pages."""
from __future__ import annotations

import re

LINK = {
    "shareholder_of": "shareholder of", "board_member_of": "board member of", "board_seat_for": "sits on a board for",
    "auditor_of": "auditor of", "subsidiary_of": "subsidiary of", "absorbed_by": "absorbed by",
    "acts_in_concert_with": "acts in concert with", "business_leased_to": "business leased to",
    "business_sold_to": "business sold to", "court_officer_of": "court-appointed officer of",
    "creditor_in_court": "creditor in court of", "creditor_of": "creditor of", "fund_holds": "fund holding shares of",
    "fund_lends_to": "fund holding bonds of", "guarantor_of": "guarantor for", "insider_of": "insider of",
    "lender_to": "lender to", "market_service_for": "market services for", "related_party": "related party of",
    "supplier_of": "supplier of", "threshold_crossing": "crossed a holding threshold in",
}
SHARED = {"shared_shareholder": "same shareholder", "shared_board_member": "same board member",
          "shared_board_seat_holder": "same company holding board seats", "shared_auditor": "same small audit firm"}
TIE_USED = {"direct_ownership_control": "control (50 % or more, or a subsidiary)",
            "direct_ownership_20_50": "a stake of 20 to 50 %",
            "shared_board_up": "a shared board member (rises only)"}
KIND = {"listed": "listed company", "delisted": "delisted company", "company": "company",
        "issuer": "issuer (shares not listed)", "fund": "investment fund", "person": "person", "state": "the State"}
PUBLICATION = {"annual_fs": "annual financial statements", "half_year_fs": "half-year financial statements",
               "fs": "financial statements", "quarterly_indicators": "quarterly figures",
               "management_report": "annual management report"}
CAUSE = {"results": "results", "dividend": "dividend", "capital_operation": "capital operation",
         "ownership_change": "change of owners", "governance": "governance", "deal": "deal",
         "distress": "financial distress", "legal_regulatory": "legal / regulatory", "rating": "rating",
         "trading": "trading (block trade, suspension...)", "none": "no company news found"}
EVENT = {"general_meeting": "general meeting", "constitution": "incorporation", "appointment": "appointment",
         "capital_increase": "capital increase", "capital_reduction": "capital reduction",
         "share_transfer": "share transfer", "business_sale": "sale of a business", "liquidation_closed": "liquidation closed",
         "deregistration": "struck off the register", "business_transfer": "business transferred (insolvency)"}

ALL = {**LINK, **{f"direct_{k}": v for k, v in LINK.items()}, **SHARED, **TIE_USED, **KIND, **PUBLICATION, **CAUSE, **EVENT}


def plain(code) -> str:
    """'direct_board_member_of' -> 'board member of'; unknown codes: underscores become spaces."""
    s = "" if code is None else str(code)
    return ALL.get(s, s.replace("_", " "))


def doc_name(label) -> str:
    """A document label as people read it: file-name underscores and dashes become spaces."""
    s = "" if label is None else str(label)
    return re.sub(r"\s+", " ", re.sub(r"(?<=\w)[_](?=\w)", " ", s)).strip()
