"""Les codes des données en mots simples (types de lien, de société, de publication, causes des chocs…), pour les pages.
Traduit en français pour le site InvestIQ."""
from __future__ import annotations

import re

LINK = {
    "shareholder_of": "actionnaire de", "board_member_of": "administrateur de", "board_seat_for": "siège au conseil pour",
    "auditor_of": "commissaire aux comptes de", "subsidiary_of": "filiale de", "absorbed_by": "absorbée par",
    "acts_in_concert_with": "agit de concert avec", "business_leased_to": "fonds de commerce loué à",
    "business_sold_to": "fonds de commerce cédé à", "court_officer_of": "mandataire de justice de",
    "creditor_in_court": "créancier en justice de", "creditor_of": "créancier de", "fund_holds": "fonds détenant des actions de",
    "fund_lends_to": "fonds détenant des obligations de", "guarantor_of": "garant de", "insider_of": "initié de",
    "lender_to": "prêteur de", "market_service_for": "services de marché pour", "related_party": "partie liée de",
    "supplier_of": "fournisseur de", "threshold_crossing": "a franchi un seuil de détention dans",
}
SHARED = {"shared_shareholder": "même actionnaire", "shared_board_member": "même administrateur",
          "shared_board_seat_holder": "même société siégeant aux conseils", "shared_auditor": "même petit cabinet d'audit"}
TIE_USED = {"direct_ownership_control": "contrôle (50 % ou plus, ou filiale)",
            "direct_ownership_20_50": "participation de 20 à 50 %",
            "shared_board_up": "administrateur commun (hausses seulement)"}
KIND = {"listed": "société cotée", "delisted": "société radiée", "company": "société",
        "issuer": "émetteur (non coté)", "fund": "fonds d'investissement", "person": "personne", "state": "l'État"}
PUBLICATION = {"annual_fs": "états financiers annuels", "half_year_fs": "états financiers semestriels",
               "fs": "états financiers", "quarterly_indicators": "indicateurs trimestriels",
               "management_report": "rapport de gestion annuel"}
CAUSE = {"results": "résultats", "dividend": "dividende", "capital_operation": "opération sur le capital",
         "ownership_change": "changement d'actionnaires", "governance": "gouvernance", "deal": "transaction",
         "distress": "difficultés financières", "legal_regulatory": "juridique / réglementaire", "rating": "notation",
         "trading": "négociation (bloc, suspension…)", "none": "aucune nouvelle de la société"}
EVENT = {"general_meeting": "assemblée générale", "constitution": "constitution", "appointment": "nomination",
         "capital_increase": "augmentation de capital", "capital_reduction": "réduction de capital",
         "share_transfer": "cession d'actions", "business_sale": "cession de fonds de commerce",
         "liquidation_closed": "clôture de liquidation", "deregistration": "radiation du registre",
         "business_transfer": "transfert de fonds (procédure collective)"}

ALL = {**LINK, **{f"direct_{k}": v for k, v in LINK.items()}, **SHARED, **TIE_USED, **KIND, **PUBLICATION, **CAUSE, **EVENT}


def plain(code) -> str:
    """'direct_board_member_of' -> 'administrateur de' ; code inconnu : les tirets bas deviennent des espaces."""
    s = "" if code is None else str(code)
    return ALL.get(s, s.replace("_", " "))


def doc_name(label) -> str:
    """Un libellé de document lisible : les tirets bas des noms de fichiers deviennent des espaces."""
    s = "" if label is None else str(label)
    return re.sub(r"\s+", " ", re.sub(r"(?<=\w)[_](?=\w)", " ", s)).strip()
