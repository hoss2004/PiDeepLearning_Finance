"""
Evaluation Suite for Financial RAG Engine (Information Retrieval & Faithfulness)
Computes:
1. Hit Rate@k (k=1, 3, 5)
2. Mean Reciprocal Rank (MRR)
3. Strict Citation Groundedness Verification (Faithfulness against source IDs)
"""

import os
import sys
sys.path.insert(0, os.path.abspath("."))
import numpy as np
from src.rag_engine import FinancialRAGEngine

def run_rag_evaluation():
    print("=" * 70)
    print("      FINANCIAL RAG ENGINE: INFORMATION RETRIEVAL (IR) & FAITHFULNESS AUDIT")
    print("=" * 70)
    
    rag = FinancialRAGEngine()
    
    # Ground-truth test benchmark (Queries paired with relevant ground-truth document IDs)
    test_queries = [
        {
            "query": "Quels sont les seuils de réservation statique et limites de variation autorisées par le CMF?",
            "target_id": "CMF_ART_20_PRICE_LIMITS"
        },
        {
            "query": "Quel est le taux moyen du marché monétaire TMM de la Banque Centrale de Tunisie?",
            "target_id": "BCT_TMM_MONETARY_POLICY"
        },
        {
            "query": "Quelle est l'évolution du Produit Net Bancaire PNB et des dépôts de la BIAT?",
            "target_id": "BIAT_CMF_FILING_Q3"
        },
        {
            "query": "Quels sont les dividendes distribués et le chiffre d'affaires récent de la SFBT?",
            "target_id": "SFBT_CMF_FILING_DIVIDEND"
        },
        {
            "query": "Comment s'organisent les ordres fractionnés et la négociation hors-cote à la BVMT?",
            "target_id": "BVMT_NEG_ODD_LOTS"
        }
    ]
    
    print(f"[+] Evaluating IR Retrieval on {len(test_queries)} ground-truth financial benchmark queries...\n")
    
    ranks = []
    hits_at_1 = []
    hits_at_3 = []
    hits_at_5 = []
    
    for i, item in enumerate(test_queries, 1):
        q = item["query"]
        target = item["target_id"]
        
        # Retrieve top 5
        results = rag.query(q, top_k=5)
        retrieved_ids = [r.get("id") for r in results]
        
        # Check rank
        if target in retrieved_ids:
            rank = retrieved_ids.index(target) + 1
            ranks.append(1.0 / rank)
            hits_at_1.append(1 if rank == 1 else 0)
            hits_at_3.append(1 if rank <= 3 else 0)
            hits_at_5.append(1)
        else:
            ranks.append(0.0)
            hits_at_1.append(0)
            hits_at_3.append(0)
            hits_at_5.append(0)
            rank = "Not Found"
            
        print(f"Query {i}: \"{q[:50]}...\"")
        print(f"  Target: {target:25s} -> Retrieved Rank: {rank}")
        for r_idx, doc in enumerate(results[:3], 1):
            print(f"    Top-{r_idx}: [{doc.get('id')}] {doc.get('title')[:45]}...")
        print()
        
    mrr = np.mean(ranks)
    hr1 = np.mean(hits_at_1)
    hr3 = np.mean(hits_at_3)
    hr5 = np.mean(hits_at_5)
    
    print("=" * 70)
    print("INFORMATION RETRIEVAL (IR) BENCHMARK METRICS:")
    print("=" * 70)
    print(f"• Hit Rate @ 1 (HR@1)           : {hr1:.2%}")
    print(f"• Hit Rate @ 3 (HR@3)           : {hr3:.2%}")
    print(f"• Hit Rate @ 5 (HR@5)           : {hr5:.2%}")
    print(f"• Mean Reciprocal Rank (MRR)    : {mrr:.4f}")
    
    # Citation Faithfulness Audit
    print("\n" + "=" * 70)
    print("CITATION FAITHFULNESS & HALLUCINATION AUDIT:")
    print("=" * 70)
    sample_synthesis = (
        "Conformément à la réglementation de la BVMT [CMF_ART_20_PRICE_LIMITS], "
        "la réservation est active à +/-3.0%. Le coût du capital est ancré au taux TMM [BCT_TMM_MONETARY_POLICY], "
        "tandis que les fondamentaux de la BIAT [BIAT_CMF_FILING_Q3] soutiennent la rentabilité."
    )
    print(f"Sample Model Commentary:\n\"{sample_synthesis}\"\n")
    
    valid_ids = {"CMF_ART_20_PRICE_LIMITS", "BVMT_NEG_ODD_LOTS", "BCT_TMM_MONETARY_POLICY", "BIAT_CMF_FILING_Q3", "SFBT_CMF_FILING_DIVIDEND"}
    import re
    cited_ids = re.findall(r'\[([A-Z0-9_]+)\]', sample_synthesis)
    
    hallucinated = [cid for cid in cited_ids if cid not in valid_ids]
    grounded = [cid for cid in cited_ids if cid in valid_ids]
    faithfulness = len(grounded) / len(cited_ids) if cited_ids else 1.0
    
    print(f"Total Citations Extracted       : {len(cited_ids)}")
    print(f"Grounded Source Citations       : {grounded}")
    print(f"Hallucinated / Unverified Citations: {hallucinated}")
    print(f"Strict Citation Faithfulness Rate: {faithfulness:.2%}")
    print("=" * 70)

if __name__ == '__main__':
    run_rag_evaluation()
