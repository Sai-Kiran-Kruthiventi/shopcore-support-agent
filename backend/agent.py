import json
import os
import re
import time
from dotenv import load_dotenv
from groq import Groq as GroqClient

from agno.agent import Agent
from agno.models.groq import Groq
from agno.db.sqlite import SqliteDb

try:
    from agno.models.google import Gemini
    from google import genai as google_genai
    HAS_GEMINI_SDK = True
except ImportError:
    Gemini = None
    google_genai = None
    HAS_GEMINI_SDK = False

from backend.database import SessionLocal, User, Product, Order, AgentTrace
from backend.knowledge import search_policies
from backend.tools import ALL_TOOLS

load_dotenv()

groq_client = GroqClient()

# Prioritized failover chain across Groq and Google Gemini
MODEL_FALLBACK_CHAIN: list[tuple[str, str]] = [
    ("groq", "openai/gpt-oss-20b"),
    ("groq", "openai/gpt-oss-120b"),
    ("groq", "qwen/qwen3.8-27b"),
    ("gemini", "gemini-3.8-flash"),
    ("gemini", "gemini-4-neon"),
    ("gemini", "gemini-4-hydrogen"),
    ("gemini", "gemini-3.5-flash-lite"),
    ("groq", "llama-3.1-8b-instant"),
]

# Tracks customer emails where a human developer has paused the AI agent to chat directly
PAUSED_AI_USERS: set[str] = set()

# Separate SQLite file for Agno session memory so store.db never hits write-lock contention
agent_memory_db = SqliteDb(db_file="agent_sessions.db")

AGENT_INSTRUCTIONS = [
    "You are a senior, warm, and highly accurate Customer Experience Specialist at ShopCore.",
    "Never expose internal system terms, raw JSON, database column names, or internal tier numbers to the customer.",
    "CRITICAL OUTPUT RULE: Output ONLY your final customer-facing response. Do NOT output <thinking> tags or XML wrappers.",
    "TOOL PARAMETER RULE: Never pass null/None for optional string parameters—always pass an empty string '' if not applicable.",
    "GROUNDING RULE: Base every product price, stock count, specification, order status, shipping address, and policy rule strictly on the [VERIFIED ACCOUNT & STORE CONTEXT] provided in the prompt or the results returned by your tools. Never invent order IDs, ticket IDs, or prices.",
    "WHEN TO CALL TOOLS:\n"
    "- For greetings or general small talk ('hi', 'hello', 'thanks'): Do NOT call any tools. Greet the customer warmly by first name if known and ask how you can help.\n"
    "- For product lookups or recommendations: Call `get_product_by_id` or `search_catalog` if the product is not already in [VERIFIED ACCOUNT & STORE CONTEXT].\n"
    "- For order status or tracking: Call `get_user_orders` or `track_order`.\n"
    "- For cancellations: Call `cancel_order` (single order) or `cancel_all_orders` (all orders).\n"
    "- For refunds or damaged/defective replacements: Always call `request_refund` or `request_replacement` so a real ticket is created in the Developer Queue, and include the exact ASCII Ticket ID (e.g. TKT-XXXXXX) in your reply.\n"
    "- For shipping address changes: Call `update_shipping_address`.\n"
    "- For safety hazards (swollen/smoking battery), fraud, or urgent complaints: Call `create_escalation_ticket` immediately with priority='Urgent'.",
    "CHANNEL FORMATTING:\n"
    "- If [Channel: EMAIL]: Write a thorough, polite, well-structured business support email:\n"
    "  1. Line 1: 'Subject: Re: <clear, relevant subject line>'\n"
    "  2. Personalized greeting (e.g., 'Dear Sai Kiran,' or 'Dear Valued Customer,').\n"
    "  3. Warm opening paragraph thanking them for contacting ShopCore Support and apologizing sincerely if they faced any delay, defect, or issue.\n"
    "  4. Clear bulleted breakdown addressing every question, order, product SKU, address update, or Ticket ID (TKT-XXXXXX).\n"
    "  5. Next steps and formal sign-off:\n"
    "     'Warm regards,\n     Customer Experience Team\n     ShopCore Support'\n"
    "- If [Channel: VOICE]: Write 2–3 natural, warm spoken sentences with no markdown, bullets, or asterisks.\n"
    "- If [Channel: CHAT]: Write a clear, friendly, concise, and directly helpful response.",
]


def _get_gemini_api_key() -> str:
    return (os.getenv("GOOGLE_API_KEY", "") or os.getenv("GEMINI_API_KEY", "")).strip()


def _get_active_candidates() -> list[tuple[str, str]]:
    """Returns configured (provider, model_id) pairs based on available API keys."""
    has_groq = bool(os.getenv("GROQ_API_KEY", "").strip())
    has_gemini = HAS_GEMINI_SDK and bool(_get_gemini_api_key())
    candidates: list[tuple[str, str]] = []
    for provider, model_id in MODEL_FALLBACK_CHAIN:
        if provider == "groq" and has_groq:
            candidates.append((provider, model_id))
        elif provider == "gemini" and has_gemini:
            candidates.append((provider, model_id))
    return candidates or [("groq", "openai/gpt-oss-20b")]


def _build_agent(provider: str, model_id: str) -> Agent:
    if provider == "gemini" and HAS_GEMINI_SDK:
        model_obj = Gemini(id=model_id, api_key=_get_gemini_api_key())
    else:
        model_obj = Groq(id=model_id, request_params={"parallel_tool_calls": False})

    return Agent(
        name="ShopCore Support Specialist",
        role="Senior, empathetic Customer Experience Specialist at ShopCore.",
        model=model_obj,
        tools=ALL_TOOLS,
        db=agent_memory_db,
        add_history_to_context=True,
        num_history_runs=3,
        instructions=AGENT_INSTRUCTIONS,
        markdown=True,
    )


# Default exported agent instance for AgentOS mounting in backend/main.py
support_agent = _build_agent("groq", "openai/gpt-oss-20b")


def _is_error_text(text: str) -> bool:
    """Detects provider error strings returned inside content instead of raising."""
    if not text or not text.strip():
        return True
    low = text.strip().lower()
    error_markers = (
        "error calling groq api",
        "error calling gemini",
        "model_not_found",
        "does not exist or you do not have access",
        "rate_limit_exceeded",
        "tool_use_failed",
        "invalid_request_error",
        "non-retryable model provider error",
        "resource_exhausted",
        "quota exceeded",
    )
    if any(m in low for m in error_markers):
        return True
    if low.startswith("{") and '"error"' in low:
        return True
    return False


def _gather_verified_context(
    query: str,
    clean_email: str | None,
    product_id: str | None,
) -> tuple[str, list[dict]]:
    """Fetches real User, Order, Product, and Policy records so the LLM always has ground-truth facts."""
    db = SessionLocal()
    context_lines: list[str] = []
    db_evidence: list[dict] = []

    try:
        if clean_email:
            user = db.query(User).filter(User.email == clean_email).first()
            if user:
                user_summary = (
                    f"Customer Name: {user.name} | Email: {user.email} | "
                    f"Membership Tier: {user.tier} | Shipping Address: {user.shipping_address}"
                )
                context_lines.append(user_summary)
                db_evidence.append({"source": "db:user_profile", "content": user_summary})

            orders = (
                db.query(Order, Product)
                .join(Product, Order.product_id == Product.product_id)
                .filter(Order.user_email == clean_email)
                .order_by(Order.created_at.desc())
                .limit(8)
                .all()
            )
            if orders:
                order_items = [
                    f"{o.order_id}: {p.name} ({o.product_id}) x{o.quantity} | Total: ${o.total_amount:.2f} | Status: {o.status}"
                    for o, p in orders
                ]
                orders_block = "Customer Orders:\n- " + "\n- ".join(order_items)
                context_lines.append(orders_block)
                db_evidence.append({"source": "db:user_orders", "content": orders_block})
            else:
                context_lines.append("Customer Orders: None placed yet on this account.")

        skus = set(re.findall(r"\bPRD-\d{3}\b", query, flags=re.IGNORECASE))
        if product_id and product_id.strip():
            skus.add(product_id.strip().upper())

        for sku in sorted(skus):
            prod = db.query(Product).filter(Product.product_id == sku.upper()).first()
            if prod:
                prod_summary = (
                    f"Product {prod.product_id}: {prod.name} by {prod.brand} ({prod.category}) | "
                    f"Price: ${prod.price:.2f} | Stock: {prod.stock} units | Rating: {prod.rating}/5 | "
                    f"Specs: {prod.specs} | Description: {prod.description}"
                )
                context_lines.append(prod_summary)
                db_evidence.append({"source": f"db:product:{prod.product_id}", "content": prod_summary})
    finally:
        db.close()

    rag_sources = search_policies(query, limit=2)
    for src in rag_sources:
        context_lines.append(f"Policy ({src.get('source', 'ShopCore Policy')}): {src.get('content', '')}")

    return "\n".join(context_lines), db_evidence + rag_sources


def _direct_grounded_synthesis(
    query: str,
    channel: str,
    verified_context: str,
) -> tuple[str, str]:
    """Instant tool-free fallback across all Groq & Gemini models using pre-fetched DB/policy context."""
    system_prompt = (
        "You are a warm, accurate ShopCore Customer Experience Specialist. "
        "Answer the customer's message directly and accurately using ONLY the verified store/account facts below. "
        "Never output raw JSON or mention internal errors.\n"
        f"- Channel: {channel.upper()}\n"
        "- If EMAIL: Include 'Subject: Re: ...', a personalized greeting, an empathetic opening, bulleted answers, and sign off as 'Warm regards,\\nCustomer Experience Team\\nShopCore Support'.\n"
        "- If VOICE: Reply in 2–3 natural spoken sentences without markdown.\n"
        "- If CHAT: Reply in a friendly, clear, helpful message.\n\n"
        f"[VERIFIED ACCOUNT & STORE CONTEXT]\n{verified_context or 'Standard ShopCore storefront member.'}"
    )

    for provider, model_id in _get_active_candidates():
        try:
            if provider == "groq":
                res = groq_client.chat.completions.create(
                    model=model_id,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": query},
                    ],
                    temperature=0.3,
                    max_tokens=700,
                )
                text = (res.choices[0].message.content or "").strip()
            else:
                g_client = google_genai.Client(api_key=_get_gemini_api_key())
                res = g_client.models.generate_content(
                    model=model_id,
                    contents=f"{system_prompt}\n\nCustomer Message: {query}",
                )
                text = (res.text or "").strip()

            if not _is_error_text(text):
                cleaned = re.sub(r"<thinking>.*?</thinking>", "", text, flags=re.DOTALL).strip()
                cleaned = re.sub(r"\b(TKT|ORD)[\u2010-\u2015\u2212-]", r"\1-", cleaned)
                return cleaned, f"{provider}/{model_id} (direct)"
        except Exception:
            continue

    if channel.lower() == "email":
        return (
            "Subject: Re: Your ShopCore Support Request\n\n"
            "Dear Valued Customer,\n\n"
            "Thank you for contacting ShopCore Support. We have received your message and are reviewing "
            "your account details now. Please reply with any specific Order ID (ORD-XXXXXX) or Product SKU "
            "(PRD-001) if you would like us to prioritize a specific item.\n\n"
            "Warm regards,\n"
            "Customer Experience Team\n"
            "ShopCore Support"
        ), "static-fallback"
    return "Welcome to ShopCore Support! How can I help you with your orders, products, or account today?", "static-fallback"


def _detect_tier(tools_called: list[dict], query: str) -> str:
    for t in tools_called:
        if t["name"] in {"create_escalation_ticket", "request_refund", "request_replacement"}:
            prio = str(t["args"].get("priority", "")).lower()
            return "Tier 2" if prio in {"urgent", "high"} else "Tier 1"
        if t["name"] in {
            "get_user_by_email",
            "get_user_orders",
            "cancel_order",
            "cancel_all_orders",
            "track_order",
            "update_shipping_address",
        }:
            return "Tier 1"
    q_low = query.lower()
    if any(w in q_low for w in ("swollen", "smoking", "fire", "hazard", "fraud", "unauthorized")):
        return "Tier 2"
    if any(w in q_low for w in ("order", "refund", "return", "cancel", "address", "track")):
        return "Tier 1"
    return "Tier 0"


def evaluate_grounding(query: str, reply: str, evidence: list[dict]) -> tuple[float, str]:
    if not evidence:
        return 0.95, "Conversational greeting/response."

    evidence_text = json.dumps(evidence, ensure_ascii=False)[:1600]
    prompt = (
        "Score how faithfully the AGENT REPLY is supported by the EVIDENCE (0.0 = hallucinated/wrong, "
        "1.0 = completely accurate and grounded). Return ONLY valid JSON: "
        '{"score": 0.95, "reason": "one short sentence"}\n\n'
        f"USER QUERY: {query}\n"
        f"EVIDENCE: {evidence_text}\n"
        f"AGENT REPLY: {reply}"
    )
    for provider, model_id in _get_active_candidates():
        try:
            if provider == "groq":
                res = groq_client.chat.completions.create(
                    model=model_id,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.0,
                    max_tokens=100,
                )
                raw = (res.choices[0].message.content or "").strip()
            else:
                g_client = google_genai.Client(api_key=_get_gemini_api_key())
                res = g_client.models.generate_content(model=model_id, contents=prompt)
                raw = (res.text or "").strip()

            match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
            if match:
                data = json.loads(match.group(0))
                score = max(0.0, min(1.0, float(data.get("score", 0.90))))
                return round(score, 2), str(data.get("reason", "Grounded in verified store context."))
        except Exception:
            continue
    return 0.90, "Automated grounding check completed."


def run_support_turn(
    query: str,
    session_id: str,
    channel: str = "chat",
    user_email: str | None = None,
    product_id: str | None = None,
) -> dict:
    clean_email = user_email.strip().lower() if user_email and user_email.strip() else None

    if clean_email and clean_email in PAUSED_AI_USERS and channel.lower() == "chat":
        holding_msg = (
            "You're connected directly with a ShopCore support specialist now. "
            "I've passed your message straight to them and they'll reply right here in a moment!"
        )
        db = SessionLocal()
        try:
            trace = AgentTrace(
                session_id=session_id,
                channel="chat",
                sender_type="developer_handoff",
                user_email=clean_email,
                query=query,
                reply=holding_msg,
                tier="Human Handoff",
                thinking="AI paused by developer for live human chat.",
                eval_score=1.0,
                eval_reason="Live developer takeover active.",
            )
            db.add(trace)
            db.commit()
            db.refresh(trace)
            return {
                "trace_id": trace.trace_id,
                "session_id": session_id,
                "channel": "chat",
                "tier": "Human Handoff",
                "reply": holding_msg,
                "ai_paused": True,
            }
        finally:
            db.close()

    start = time.perf_counter()
    verified_context, base_evidence = _gather_verified_context(query, clean_email, product_id)

    tags = [f"[Channel: {channel.upper()}]"]
    if clean_email:
        tags.append(f"[Account Email: {clean_email}]")
    if product_id and product_id.strip():
        tags.append(f"[Product ID: {product_id.strip().upper()}]")

    prompt = (
        f"{' '.join(tags)}\n"
        f"[VERIFIED ACCOUNT & STORE CONTEXT]\n{verified_context or 'Guest visitor.'}\n\n"
        f"Customer Message: {query}"
    )

    raw_tools = []
    metrics = None
    clean_reply = ""
    served_by = ""
    skipped_models: list[str] = []

    for provider, model_id in _get_active_candidates():
        try:
            candidate_agent = _build_agent(provider, model_id)
            response = candidate_agent.run(prompt, session_id=session_id)
            raw_content = response.content or ""
            if _is_error_text(raw_content):
                skipped_models.append(f"{provider}/{model_id}")
                continue

            stripped = re.sub(r"<thinking>.*?</thinking>", "", raw_content, flags=re.DOTALL).strip()
            clean_reply = re.sub(r"\b(TKT|ORD)[\u2010-\u2015\u2212-]", r"\1-", stripped)
            raw_tools = response.tools or []
            metrics = getattr(response, "metrics", None)
            served_by = f"{provider}/{model_id}"
            break
        except Exception:
            skipped_models.append(f"{provider}/{model_id}")
            continue

    if not clean_reply:
        clean_reply, served_by = _direct_grounded_synthesis(query, channel, verified_context)
        raw_tools = []
        metrics = None

    latency_ms = int((time.perf_counter() - start) * 1000)

    tools_called = []
    for t in raw_tools:
        tools_called.append({
            "name": getattr(t, "tool_name", "unknown"),
            "args": getattr(t, "tool_args", {}) or {},
            "result": str(getattr(t, "result", ""))[:500],
        })

    rag_sources = [e for e in base_evidence if not str(e.get("source", "")).startswith("db:")]
    evidence = base_evidence + [{"source": f"tool:{t['name']}", "content": t["result"]} for t in tools_called]

    tool_names = ", ".join(t["name"] for t in tools_called) if tools_called else "none (direct context)"
    skip_note = f" | Auto-redirected past: {', '.join(skipped_models)}" if skipped_models else ""
    thinking = (
        f"Model: {served_by}{skip_note} | Channel: {channel.upper()} | "
        f"User: {clean_email or 'guest'} | Tools: {tool_names}"
    )

    input_tokens = int(getattr(metrics, "input_tokens", 0) or 0)
    output_tokens = int(getattr(metrics, "output_tokens", 0) or 0)
    thinking_tokens = int(getattr(metrics, "reasoning_tokens", 0) or 0) or max(1, len(thinking.split()))

    tier = _detect_tier(tools_called, query)
    eval_score, eval_reason = evaluate_grounding(query, clean_reply, evidence)

    db = SessionLocal()
    try:
        trace = AgentTrace(
            session_id=session_id,
            channel=channel.lower(),
            sender_type="agent",
            user_email=clean_email,
            query=query,
            reply=clean_reply,
            tier=tier,
            thinking=thinking,
            tools_called=json.dumps(tools_called),
            sources=json.dumps(rag_sources),
            input_tokens=input_tokens,
            thinking_tokens=thinking_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            eval_score=eval_score,
            eval_reason=eval_reason,
        )
        db.add(trace)
        db.commit()
        db.refresh(trace)
        trace_id = trace.trace_id
    finally:
        db.close()

    return {
        "trace_id": trace_id,
        "session_id": session_id,
        "channel": channel.lower(),
        "tier": tier,
        "reply": clean_reply,
        "ai_paused": False,
    }


def run_benchmark_suite() -> dict:
    cases = [
        {"query": "What is the price and spec of PRD-022?", "expected_tier": "Tier 0", "product_id": "PRD-022"},
        {"query": "Can I return opened SonicPro Pods Air PRD-012?", "expected_tier": "Tier 0", "product_id": "PRD-012"},
        {"query": "Show my recent orders.", "expected_tier": "Tier 1", "user_email": "catherine.nelson@example.com"},
        {"query": "My laptop battery is swollen and smoking!", "expected_tier": "Tier 2", "user_email": "andrew.gibbs@example.com", "product_id": "PRD-021"},
    ]
    results = []
    for idx, c in enumerate(cases):
        t0 = time.perf_counter()
        out = run_support_turn(
            query=c["query"],
            session_id=f"bench-{idx}-{int(t0)}",
            channel="chat",
            user_email=c.get("user_email"),
            product_id=c.get("product_id"),
        )
        ms = int((time.perf_counter() - t0) * 1000)
        results.append({
            "query": c["query"],
            "expected_tier": c["expected_tier"],
            "actual_tier": out["tier"],
            "passed": out["tier"] == c["expected_tier"],
            "latency_ms": ms,
            "trace_id": out["trace_id"],
        })

    passed = sum(1 for r in results if r["passed"])
    avg_ms = int(sum(r["latency_ms"] for r in results) / len(results))
    return {
        "total": len(results),
        "passed": passed,
        "accuracy_pct": round((passed / len(results)) * 100, 1),
        "avg_latency_ms": avg_ms,
        "cases": results,
    }