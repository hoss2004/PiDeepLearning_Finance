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
                tkr = str(row.get("ticker", "")).strip()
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
        """
        if ticker not in self.G:
            return {"ticker": ticker, "corporate_actions": [], "sector": "Unknown", "triplets": []}

        cutoff = pd.Timestamp(as_of_date) if as_of_date else pd.Timestamp.max

        visited = set()
        queue = deque([(ticker, 0)])
        triplets = []
        corporate_actions = []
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

                    # Collect corporate actions
                    node_data = self.G.nodes.get(neighbor, {})
                    if node_data.get("node_type") == "CORPORATE_ACTION":
                        corporate_actions.append({
                            "type": node_data.get("action_type", ""),
                            "ex_date": node_data.get("ex_date", ""),
                            "value": node_data.get("value", ""),
                            "nature": node_data.get("nature", ""),
                        })

                    if node_data.get("node_type") == "SECTOR":
                        sector_name = node_data.get("name", sector_name)

                    if rel == "HAS_CONSTITUENT" and neighbor != ticker:
                        sector_peers.append(neighbor)

                    if node_data.get("node_type") == "RULE":
                        rules_found.append({
                            "rule_id": neighbor,
                            "title": node_data.get("title", ""),
                            "desc": node_data.get("desc", ""),
                        })

                if dist + 1 <= hops:
                    queue.append((neighbor, dist + 1))

        # Sort corporate actions newest first
        corporate_actions.sort(key=lambda x: str(x.get("ex_date", "")), reverse=True)

        # Build clean textual narrative
        lines = [f"### Corporate Action & Regulatory Knowledge Graph for {ticker}:"]
        lines.append(f"- **Sector:** {sector_name} (Peers: {', '.join(sorted(set(sector_peers))[:5])})")
        lines.append(f"- **Audited Corporate Actions (<= {as_of_date or 'Latest'}):** {len(corporate_actions)} events on record")
        for ca in corporate_actions[:5]:
            val_str = f" [Value: {ca['value']}]" if ca['value'] else ""
            lines.append(f"  * {ca['ex_date']} | {ca['type'].upper()}{val_str} ({ca['nature'][:60]}...)")
        lines.append("- **Governing CMF/BVMT Microstructure Rules:**")
        for r in rules_found[:2]:
            lines.append(f"  * {r['title']}: {r['desc']}")

        formatted_summary = "\n".join(lines)

        return {
            "ticker": ticker,
            "as_of_date": str(cutoff.date()) if as_of_date else "LATEST",
            "sector": sector_name,
            "sector_peers": sorted(set(sector_peers)),
            "n_corporate_actions": len(corporate_actions),
            "corporate_actions": corporate_actions[:10],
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
    """Module-level entry point to query the corporate actions knowledge graph."""
    global _SINGLETON_GRAPH
    if _SINGLETON_GRAPH is None:
        _SINGLETON_GRAPH = BVMTKnowledgeGraph()
    return _SINGLETON_GRAPH.query(ticker, as_of_date, hops=hops)


if __name__ == "__main__":
    print("[graph_rag] Querying corporate actions graph for BIAT...")
    res = query_corporate_graph("BIAT", as_of_date="2026-11-20")
    print(res["formatted_summary"])
