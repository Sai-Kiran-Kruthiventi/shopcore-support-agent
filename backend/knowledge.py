import os
from pathlib import Path
from dotenv import load_dotenv

from agno.knowledge.knowledge import Knowledge
from agno.vectordb.lancedb import LanceDb, SearchType
from agno.knowledge.embedder.google import GeminiEmbedder

load_dotenv()

POLICY_DIR = Path("data/policies")
LANCEDB_URI = "./lancedb_data"

# 1. Local vector database with Hybrid Search (Semantic Vector + BM25 Keyword)
vector_db = LanceDb(
    uri=LANCEDB_URI,
    table_name="store_policies",
    search_type=SearchType.hybrid,
    embedder=GeminiEmbedder(id="gemini-embedding-2"),
)

# 2. Agno Knowledge wrapper that our agent uses to search policies
knowledge_base = Knowledge(
    name="Store Policy Knowledge Base",
    vector_db=vector_db,
)


# 3. Default store policies
DEFAULT_POLICIES = {
    "01_returns_and_refunds.md": """# Returns, Cancellations & Refunds Policy
- Return Window: Standard members have 30 calendar days from delivery to request a return. Prime members have 45 calendar days.
- Return Shipping Fee: Standard members pay a flat $5.99 return label fee (deducted from refund). Prime members get $0.00 free return shipping.
- Hygiene Rule: In-ear audio products (such as SonicPro Pods Air, PRD-012) cannot be returned once opened unless they have a verified hardware defect.
- Order Cancellation: Orders can only be cancelled while status is 'Processing' (within 2 hours for Standard, 6 hours for Prime). Shipped or Delivered orders cannot be cancelled directly—customers must initiate a return instead.
- High-Value Refunds: Any single refund or cancellation above $250.00 requires manual Developer/Manager review.
""",
    "02_shipping_and_prime.md": """# Shipping & Membership Tiers Policy
- Standard Membership ($0/year): Free Standard Ground shipping (3-5 business days) on orders $50.00 and above. Orders under $50.00 pay $6.99 shipping.
- Prime Membership ($79/year): Free Express 2-Day shipping on all orders with $0 minimum, free return labels, and extended 45-day returns.
- International Shipping: Currently we ship domestically only; APO/FPO addresses require Standard Ground (5-8 business days).
""",
    "03_warranty_and_safety.md": """# Hardware Warranty & Battery Safety Policy
- Warranty Coverage: All Electronics, Computing, Audio, and Smart Home products carry a 1-year limited manufacturer warranty (2 years for Prime members) covering factory defects.
- Accidental Damage: Drops, liquid spills, and unauthorized repairs are not covered under the standard warranty.
- Battery Safety Hazard (Urgent Escalation): If any device with a lithium-ion battery is overheating, smoking, emitting odor, or has a swollen casing, instruct the user to stop charging/using it immediately, place it on a non-flammable surface, do not puncture it, and escalate immediately with Urgent priority.
""",
    "04_payments_and_security.md": """# Billing Disputes, Fraud & Account Security Policy
- Accepted Payments: Visa, Mastercard, Amex, UPI/NetBanking, and Store Gift Cards.
- Duplicate Charges & Chargebacks: Never promise an instant manual refund in chat for duplicate billing or chargeback threats—create a High-priority escalation ticket for human billing review.
- Account Takeover / Unauthorized Orders: If a user reports a hacked account or an order they did not place, immediately create an Urgent escalation ticket and advise them to reset their password and check their bank statements.
""",
}


def build_knowledge_base():
    """Creates policy markdown files if missing and embeds them into LanceDB."""
    POLICY_DIR.mkdir(parents=True, exist_ok=True)

    print("Ingesting policy documents into LanceDB (Hybrid Index)...")
    for filename, text in DEFAULT_POLICIES.items():
        filepath = POLICY_DIR / filename
        if not filepath.exists():
            filepath.write_text(text.strip(), encoding="utf-8")

        knowledge_base.insert(
            name=filename,
            path=str(filepath),
            skip_if_exists=True,
        )
    print("Hybrid knowledge base ready in ./lancedb_data")


def search_policies(query: str, limit: int = 3) -> list[dict]:
    """Fetches top matching policy chunks + hybrid relevance scores for Developer Evals."""
    results = knowledge_base.search(query=query, max_results=limit)
    chunks = []
    for doc in results:
        meta = doc.meta_data if isinstance(doc.meta_data, dict) else {}
        raw_score = getattr(doc, "reranking_score", None) or meta.get("_relevance_score")
        if raw_score is None and "_distance" in meta:
            raw_score = max(0.0, 1.0 - float(meta["_distance"]))

        chunks.append({
            "source": doc.name or meta.get("file_name", "policy_doc"),
            "content": doc.content.strip(),
            "similarity": round(float(raw_score), 3) if raw_score is not None else None,
        })
    return chunks


if __name__ == "__main__":
    build_knowledge_base()
    print("\nTest Hybrid Search ('PRD-012 opened earbuds return'):")
    for item in search_policies("Can I return opened PRD-012 earbuds?"):
        print(f"- [{item['source']}] (score={item['similarity']}): {item['content'][:90]}...")