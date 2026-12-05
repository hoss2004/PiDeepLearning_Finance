"""
graph_rag.py — Knowledge Graph RAG for BVMT Corporate Actions & CMF Rules
==========================================================================
Constructs a heterogeneous knowledge graph (NetworkX) using the audited 362
AFC corporate actions (data/raw/corporate_actions_afc.csv), 20 liquid sector
mappings, and BVMT/CMF regulatory nodes.

Triplets schema:
  - (Ticker, PAID_DIVIDEND, Value, Date)
  - (Ticker, BONUS_ISSUE, Value, Date)
  - (Ticker, NOMINAL_SPLIT, Value, Date)
  - (Ticker, RIGHTS_ISSUE, Value, Date)
  - (Ticker, IN_SECTOR, SectorName)
  - (Ticker, REGULATED_BY, RuleNode)

Exposes `query_corporate_graph(ticker, as_of_date=None, hops=2) -> dict`
using BFS graph exploration.
Strictly separates direct target-ticker actions from 2-hop sector peer events.
"""

from __future__ import annotations

import os
import sys
import warnings
import networkx as nx
import pandas as pd
from pathlib import Path
from collections import deque
from typing import Optional, List, Dict, Any, Tuple

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

AFC_CSV = ROOT / "data" / "raw" / "corporate_actions_afc.csv"

# ── Sector Mappings for CORE 20 liquid BVMT equities ─────────────────────────
SECTOR_MAP = {
    "BIAT":  "Banking & Financial Services",
    "BT":    "Banking & Financial Services",
    "UIB":   "Banking & Financial Services",
    "BNA":   "Banking & Financial Services",
    "ATB":   "Banking & Financial Services",
    "BH":    "Banking & Financial Services",
    "AB":    "Banking & Financial Services",
    "TJARI": "Banking & Financial Services",
    "SFBT":  "Beverage & Consumer Staples",
    "PGH":   "Diversified Conglomerate / Food & Poultry",
    "DH":    "Agri-Food & Dairy Distribution",
    "SAH":   "Consumer Hygiene & Healthcare",
    "UMED":  "Pharmaceuticals & Healthcare",
    "TPR":   "Industrial Metals & Aluminum",
    "SOTUV": "Industrial Glass Packaging",
    "OTH":   "Automotive Cables & Electronics",
    "ARTES": "Automobile Distribution (Renault/Dacia)",
    "NAKL":  "Automobile Distribution (VAG Group)",
    "STAR":  "Insurance & Reinsurance",
    "TLS":   "Financial Leasing & Factoring",
}

# ── Foundational CMF & BVMT Rule Nodes ───────────────────────────────────────
CMF_RULES = {
    "CMF_ART_20_PRICE_LIMITS": {
        "title": "CMF Article 20: Daily Price Limits & Reservation Ceilings",
        "description": "Stock price variations are bounded by a ±3.0% threshold for continuous group equities, with reservation triggers allowing up to ±6.0% maximum intra-day expansion."
    },
    "BVMT_EX_DATE_ADJUSTMENT": {
        "title": "BVMT Ex-Date Capital Operations Technical Adjustment",
        "description": "Historical prices undergo retroactive adjustment on ex-date for cash dividends and bonus share attributions to preserve continuous returns."
    },
    "BCT_TMM_MONETARY_POLICY": {
        "title": "BCT Monetary Policy & Taux Moyen du Marché Monétaire (TMM)",
        "description": "TMM (around 7.50% - 8.00%) serves as the risk-free hurdle rate for equity valuation on Bourse de Tunis."
    },
    "BVMT_ODD_LOTS_RULE": {
        "title": "BVMT Article 45: Odd-Lots & Fractional Order Splitting",
        "description": "Market orders below standardized round lots execute on secondary odd-lot book with illiquidity discounts."
    }
}


class BVMTKnowledgeGraph:
    """Heterogeneous Knowledge Graph of BVMT Corporate Actions & Market Microstructure."""

    def __init__(self):
        self.G = nx.MultiDiGraph()
        self._build_graph()

    def _build_graph(self):
        """Populate the graph from CSV corporate actions, sectors, and rules."""
        # 1. Add CMF Rule Nodes
        for rule_id, rule_info in CMF_RULES.items():
            self.G.add_node(rule_id, node_type="RULE", title=rule_info["title"], desc=rule_info["description"])

        # 2. Add Sectors & Ticker Sectors
        for ticker, sector in SECTOR_MAP.items():
            self.G.add_node(ticker, node_type="TICKER")
            sector_node = f"SECTOR_{sector}"
            self.G.add_node(sector_node, node_type="SECTOR", name=sector)
            self.G.add_edge(ticker, sector_node, relation="IN_SECTOR")
            self.G.add_edge(sector_node, ticker, relation="HAS_CONSTITUENT")

            # Link tickers to CMF general price threshold rule
            self.G.add_edge(ticker, "CMF_ART_20_PRICE_LIMITS", relation="REGULATED_BY")
            self.G.add_edge(ticker, "BVMT_EX_DATE_ADJUSTMENT", relation="SUBJECT_TO_ADJUSTMENT")

        # 3. Add 362 Corporate Actions
        if AFC_CSV.exists():
            df_ca = pd.read_csv(AFC_CSV)
            rel_map = {
                "dividend": "PAID_DIVIDEND",
                "bonus_issue": "BONUS_ISSUE",
                "nominal_split": "NOMINAL_SPLIT",
                "rights_or_other": "RIGHTS_ISSUE",
            }

            for idx, row in df_ca.iterrows():
                tkr = str(row.get("ticker", "")).strip().upper()
                if not tkr:
                    continue
                ca_type = str(row.get("type", "")).strip().lower()
                relation = rel_map.get(ca_type, "CORPORATE_ACTION")
                ex_date = str(row.get("ex_date", "")).strip()
                val = row.get("value", "")
                nature = str(row.get("nature", ""))

                ca_node_id = f"CA_{tkr}_{ex_date}_{idx}"
                self.G.add_node(
                    ca_node_id,
                    node_type="CORPORATE_ACTION",
                    action_type=ca_type,
                    ticker=tkr,
                    ex_date=ex_date,
                    value=val,
                    nature=nature,
                )
                self.G.add_edge(tkr, ca_node_id, relation=relation, ex_date=ex_date, value=val)
                self.G.add_edge(ca_node_id, "BVMT_EX_DATE_ADJUSTMENT", relation="GOVERNED_BY")

            print(f"[graph_rag] Knowledge Graph built: {self.G.number_of_nodes()} nodes, {self.G.number_of_edges()} edges.")
        else:
            print(f"[graph_rag] Warning: AFC CSV not found at {AFC_CSV}")

    def query(
        self,
        ticker: str,
        as_of_date: Optional[str] = None,
        hops: int = 2,
    ) -> Dict[str, Any]:
        """
        Executes Breadth-First Search (BFS) starting from `ticker` up to `hops` depth.
        Filters historical corporate actions to strictly <= as_of_date.
        Strictly distinguishes direct actions from 2-hop sector peer actions.
        """
        ticker = ticker.upper().strip()
        if ticker not in self.G:
            return {
                "ticker": ticker,
                "direct_corporate_actions": [],
                "corporate_actions": [],
                "sector_peer_events": [],
                "sector": "Unknown",
                "triplets": [],
                "n_direct_actions": 0,
                "n_corporate_actions": 0,
            }

        cutoff = pd.Timestamp(as_of_date) if as_of_date else pd.Timestamp.max

        visited = set()
        queue = deque([(ticker, 0)])
        triplets = []

        direct_actions = []
        sector_peer_actions = []
        seen_direct = set()
        seen_peer = set()

        sector_name = SECTOR_MAP.get(ticker, "Unknown Sector")
        sector_peers = []
        rules_found = []

        while queue:
            curr_node, dist = queue.popleft()
            if dist > hops or curr_node in visited:
                continue
            visited.add(curr_node)

            for neighbor in self.G.neighbors(curr_node):
                edge_dict = self.G.get_edge_data(curr_node, neighbor)
                for key, edge_attrs in edge_dict.items():
                    rel = edge_attrs.get("relation", "RELATED_TO")
                    val = edge_attrs.get("value", "")
                    ex_dt_str = edge_attrs.get("ex_date", "")

                    # Check causal date constraint on corporate action nodes
                    if ex_dt_str:
                        try:
                            if pd.Timestamp(ex_dt_str) > cutoff:
                                continue  # Future event w.r.t as_of_date
                        except Exception:
                            pass

                    # Record triplet
                    triplets.append((curr_node, rel, neighbor, str(val) if val else ""))

                    # Inspect node type
                    node_data = self.G.nodes.get(neighbor, {})
                    if node_data.get("node_type") == "CORPORATE_ACTION":
                        node_tkr = str(node_data.get("ticker", "")).upper()
                        ca_item = {
                            "ticker": node_tkr,
                            "type": node_data.get("action_type", ""),
                            "ex_date": node_data.get("ex_date", ""),
                            "value": node_data.get("value", ""),
                            "nature": node_data.get("nature", ""),
                        }
                        dedup_key = (ca_item["ticker"], str(ca_item["ex_date"]), str(ca_item["type"]), str(ca_item["value"]))

                        # STRICT DIVISION: direct vs peer
                        if node_tkr == ticker:
                            if dedup_key not in seen_direct:
                                seen_direct.add(dedup_key)
                                direct_actions.append(ca_item)
                        else:
                            if dedup_key not in seen_peer:
                                seen_peer.add(dedup_key)
                                sector_peer_actions.append(ca_item)

                    elif node_data.get("node_type") == "SECTOR":
                        sector_name = node_data.get("name", sector_name)

                    elif rel == "HAS_CONSTITUENT" and neighbor != ticker:
                        sector_peers.append(neighbor)

                    elif node_data.get("node_type") == "RULE":
                        rules_found.append({
                            "rule_id": neighbor,
                            "title": node_data.get("title", ""),
                            "desc": node_data.get("desc", ""),
                        })

                if dist + 1 <= hops:
                    queue.append((neighbor, dist + 1))

        # Sort corporate actions newest first
        direct_actions.sort(key=lambda x: str(x.get("ex_date", "")), reverse=True)
        sector_peer_actions.sort(key=lambda x: str(x.get("ex_date", "")), reverse=True)

        # Build clean textual narrative with NO peer bleed
        lines = [f"### Corporate Action & Regulatory Knowledge Graph for {ticker}:"]
        lines.append(f"- **Sector:** {sector_name} (Peers: {', '.join(sorted(set(sector_peers))[:5])})")
        lines.append(f"- **Audited Direct Corporate Actions for {ticker} (<= {as_of_date or 'Latest'}):** {len(direct_actions)} verified events")
        for ca in direct_actions[:6]:
            val_str = f" [Value: {ca['value']}]" if ca['value'] and str(ca['value']) != 'nan' else ""
            nature_snippet = f" - {ca['nature'][:50]}" if ca['nature'] and str(ca['nature']) != 'nan' else ""
            lines.append(f"  * {ca['ex_date']} | {ca['type'].upper()}{val_str}{nature_snippet}")
        if sector_peer_actions:
            lines.append(f"- **Sector Peer Context (2-Hop Reference):** {len(sector_peer_actions)} events across peers ({', '.join(sorted(set(sector_peers))[:4])})")
        lines.append("- **Governing CMF/BVMT Microstructure Rules:**")
        for r in rules_found[:2]:
            lines.append(f"  * {r['title']}: {r['desc']}")

        formatted_summary = "\n".join(lines)

        return {
            "ticker": ticker,
            "as_of_date": str(cutoff.date()) if as_of_date else "LATEST",
            "sector": sector_name,
            "sector_peers": sorted(set(sector_peers)),
            "n_direct_actions": len(direct_actions),
            "n_corporate_actions": len(direct_actions),
            "direct_corporate_actions": direct_actions,
            "corporate_actions": direct_actions,  # backwards compatibility: strictly direct actions
            "sector_peer_events": sector_peer_actions[:10],
            "n_peer_events": len(sector_peer_actions),
            "rules": rules_found[:3],
            "triplets_count": len(triplets),
            "triplets": triplets[:25],
            "formatted_summary": formatted_summary,
        }


_SINGLETON_GRAPH: Optional[BVMTKnowledgeGraph] = None

def query_corporate_graph(
    ticker: str,
    as_of_date: Optional[str] = None,
    hops: int = 2,
) -> Dict[str, Any]:
    global _SINGLETON_GRAPH
    if _SINGLETON_GRAPH is None:
        _SINGLETON_GRAPH = BVMTKnowledgeGraph()
    return _SINGLETON_GRAPH.query(ticker, as_of_date, hops=hops)


if __name__ == "__main__":
    res = query_corporate_graph("BIAT", as_of_date="2026-11-20")
    print(f"Direct actions count for BIAT: {res['n_direct_actions']}")
    for ca in res["direct_corporate_actions"]:
        print(f"  - {ca['ex_date']} | {ca['type']} | {ca['value']} | {ca['nature']}")
