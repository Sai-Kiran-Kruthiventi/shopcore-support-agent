import inspect
from backend.database import SessionLocal, User, Product, Order, Ticket

ENABLED_TOOLS: dict[str, bool] = {
    "get_product_by_id": True,
    "get_user_by_email": True,
    "get_user_orders": True,
    "cancel_order": True,
    "create_escalation_ticket": True,
}

TOOL_CALL_COUNTS: dict[str, int] = {name: 0 for name in ENABLED_TOOLS}

TOOL_METADATA: dict[str, dict] = {
    "get_product_by_id": {
        "category": "Catalog Operations",
        "tier": "Tier 0",
        "classes_used": ["SessionLocal", "Product"],
        "methods_performed": [
            "Normalizes SKU string to uppercase",
            "Executes SQLAlchemy primary-key lookup on products table",
            "Returns price, stock count, rating, description, and hardware specs",
        ],
    },
    "get_user_by_email": {
        "category": "Identity & Account",
        "tier": "Tier 1",
        "classes_used": ["SessionLocal", "User"],
        "methods_performed": [
            "Normalizes email address to lowercase",
            "Queries users table for verified customer profile",
            "Returns registered name and membership tier (Standard / Prime)",
        ],
    },
    "get_user_orders": {
        "category": "Order Management",
        "tier": "Tier 1",
        "classes_used": ["SessionLocal", "User", "Order", "Product"],
        "methods_performed": [
            "Verifies customer account existence by email",
            "Performs SQL INNER JOIN between orders and products",
            "Sorts order history newest-first with quantities, totals, and statuses",
        ],
    },
    "cancel_order": {
        "category": "Order Management",
        "tier": "Tier 1",
        "classes_used": ["SessionLocal", "Order"],
        "methods_performed": [
            "Validates order ownership against user_email",
            "Enforces 'Processing' status gate before cancellation",
            "Enforces $250.00 autonomous refund threshold (flags escalation above limit)",
            "Updates order status to 'Cancelled' and commits transaction",
        ],
    },
    "create_escalation_ticket": {
        "category": "Escalation & Ticketing",
        "tier": "Tier 2",
        "classes_used": ["SessionLocal", "User", "Ticket"],
        "methods_performed": [
            "Resolves optional customer email and product SKU references",
            "Normalizes urgency priority (Medium / High / Urgent)",
            "Inserts new Open ticket row into tickets table for Developer resolution",
        ],
    },
}


def _track_call(tool_name: str) -> str | None:
    TOOL_CALL_COUNTS[tool_name] = TOOL_CALL_COUNTS.get(tool_name, 0) + 1
    if not ENABLED_TOOLS.get(tool_name, True):
        return f"Tool '{tool_name}' is currently disabled by the developer."
    return None


def get_product_by_id(product_id: str) -> dict:
    """Look up exact price, stock, specs, and description for a product using its product_id (e.g. 'PRD-001').

    Args:
        product_id: The unique product SKU such as 'PRD-001' or 'PRD-022'.
    """
    if err := _track_call("get_product_by_id"):
        return {"found": False, "error": err}

    db = SessionLocal()
    try:
        prod = db.query(Product).filter(Product.product_id == product_id.strip().upper()).first()
        if not prod:
            return {"found": False, "error": f"No product found with ID '{product_id}'."}
        return {
            "found": True,
            "product_id": prod.product_id,
            "name": prod.name,
            "category": prod.category,
            "brand": prod.brand,
            "price": prod.price,
            "rating": prod.rating,
            "stock": prod.stock,
            "description": prod.description,
            "specs": prod.specs,
        }
    finally:
        db.close()


def get_user_by_email(user_email: str) -> dict:
    """Verify a customer account and retrieve their name and membership tier using their email address.

    Args:
        user_email: The customer's registered email address.
    """
    if err := _track_call("get_user_by_email"):
        return {"found": False, "error": err}

    db = SessionLocal()
    try:
        user = db.query(User).filter(User.email == user_email.strip().lower()).first()
        if not user:
            return {"found": False, "error": f"No customer account found for '{user_email}'."}
        return {
            "found": True,
            "email": user.email,
            "name": user.name,
            "tier": user.tier,
        }
    finally:
        db.close()


def get_user_orders(user_email: str) -> dict:
    """Fetch all orders placed by a customer account using their email address, sorted newest first.

    Args:
        user_email: The customer's registered email address.
    """
    if err := _track_call("get_user_orders"):
        return {"found": False, "error": err}

    db = SessionLocal()
    try:
        clean_email = user_email.strip().lower()
        user = db.query(User).filter(User.email == clean_email).first()
        if not user:
            return {"found": False, "error": f"Customer '{user_email}' not found."}

        rows = (
            db.query(Order, Product)
            .join(Product, Order.product_id == Product.product_id)
            .filter(Order.user_email == clean_email)
            .order_by(Order.created_at.desc())
            .all()
        )
        orders = [
            {
                "order_id": o.order_id,
                "product_id": o.product_id,
                "product_name": p.name,
                "quantity": o.quantity,
                "total_amount": o.total_amount,
                "status": o.status,
                "created_at": o.created_at.strftime("%Y-%m-%d %H:%M"),
            }
            for o, p in rows
        ]
        return {"found": True, "user_email": clean_email, "order_count": len(orders), "orders": orders}
    finally:
        db.close()


def cancel_order(user_email: str, order_id: str) -> dict:
    """Cancel a customer's order if its status is 'Processing' and total is $250 or less.

    Args:
        user_email: The customer's registered email address.
        order_id: The order ID to cancel (e.g. 'ORD-A1B2C3').
    """
    if err := _track_call("cancel_order"):
        return {"success": False, "error": err}

    db = SessionLocal()
    try:
        clean_email = user_email.strip().lower()
        order = (
            db.query(Order)
            .filter(Order.order_id == order_id.strip().upper(), Order.user_email == clean_email)
            .first()
        )
        if not order:
            return {"success": False, "error": f"Order '{order_id}' not found for '{user_email}'."}

        if order.status != "Processing":
            return {
                "success": False,
                "error": f"Cannot cancel order '{order.order_id}' because its status is '{order.status}'. Only 'Processing' orders can be cancelled.",
            }

        if order.total_amount > 250.00:
            return {
                "success": False,
                "requires_escalation": True,
                "error": f"Order '{order.order_id}' is ${order.total_amount:.2f} (above $250.00 limit). Escalate to Developer review.",
            }

        order.status = "Cancelled"
        db.commit()
        return {
            "success": True,
            "order_id": order.order_id,
            "product_id": order.product_id,
            "new_status": "Cancelled",
            "refunded_amount": order.total_amount,
        }
    finally:
        db.close()


def create_escalation_ticket(
    category: str,
    priority: str,
    summary: str,
    user_email: str = "",
    product_id: str = "",
    channel: str = "chat",
) -> dict:
    """Create a support ticket in the Developer queue for Tier 1 returns or Tier 2 critical escalations.

    Args:
        category: Short issue category (e.g. 'Return Request', 'Battery Hazard', 'Billing Dispute', 'Account Security').
        priority: Ticket urgency: 'Medium', 'High', or 'Urgent'.
        summary: Clear description of the issue and context for the developer.
        user_email: Optional customer email address if known.
        product_id: Optional related product SKU (e.g. 'PRD-011') if known.
        channel: Support channel ('chat', 'email', or 'voice').
    """
    if err := _track_call("create_escalation_ticket"):
        return {"created": False, "error": err}

    db = SessionLocal()
    try:
        resolved_email = None
        if user_email and user_email.strip():
            user = db.query(User).filter(User.email == user_email.strip().lower()).first()
            if user:
                resolved_email = user.email

        clean_pid = product_id.strip().upper() if product_id and product_id.strip() else None
        clean_priority = priority.strip().capitalize()
        if clean_priority not in {"Medium", "High", "Urgent"}:
            clean_priority = "High"

        ticket = Ticket(
            user_email=resolved_email,
            product_id=clean_pid,
            channel=channel.strip().lower() or "chat",
            priority=clean_priority,
            category=category.strip(),
            summary=summary.strip(),
            status="Open",
        )
        db.add(ticket)
        db.commit()
        db.refresh(ticket)
        return {
            "created": True,
            "ticket_id": ticket.ticket_id,
            "priority": ticket.priority,
            "user_email": ticket.user_email,
            "product_id": ticket.product_id,
            "status": ticket.status,
        }
    finally:
        db.close()


ALL_TOOLS = [
    get_product_by_id,
    get_user_by_email,
    get_user_orders,
    cancel_order,
    create_escalation_ticket,
]

TOOL_MAP = {fn.__name__: fn for fn in ALL_TOOLS}


def get_tool_registry() -> list[dict]:
    """Introspects ALL_TOOLS with full classes, methods, signatures, and source code for /tools."""
    registry = []
    for fn in ALL_TOOLS:
        sig = inspect.signature(fn)
        params = [
            {
                "name": p_name,
                "type": p.annotation.__name__ if hasattr(p.annotation, "__name__") else str(p.annotation),
                "required": p.default is inspect.Parameter.empty,
                "default": None if p.default is inspect.Parameter.empty else p.default,
            }
            for p_name, p in sig.parameters.items()
        ]
        full_doc = inspect.getdoc(fn) or ""
        summary = full_doc.splitlines()[0] if full_doc else ""
        meta = TOOL_METADATA.get(fn.__name__, {})
        ret_type = sig.return_annotation.__name__ if hasattr(sig.return_annotation, "__name__") else str(sig.return_annotation)

        registry.append({
            "name": fn.__name__,
            "module": fn.__module__,
            "category": meta.get("category", "General"),
            "tier": meta.get("tier", "Tier 0"),
            "signature": f"def {fn.__name__}{sig}",
            "return_type": ret_type,
            "description": summary,
            "full_docstring": full_doc,
            "parameters": params,
            "classes_used": meta.get("classes_used", []),
            "methods_performed": meta.get("methods_performed", []),
            "source_code": inspect.getsource(fn),
            "enabled": ENABLED_TOOLS.get(fn.__name__, True),
            "call_count": TOOL_CALL_COUNTS.get(fn.__name__, 0),
        })
    return registry


def execute_tool_manually(tool_name: str, args: dict) -> dict:
    fn = TOOL_MAP.get(tool_name)
    if not fn:
        return {"error": f"Unknown tool '{tool_name}'."}
    return fn(**args)