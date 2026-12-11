import inspect
from sqlalchemy import or_
from backend.database import SessionLocal, User, Product, Order, Ticket

ENABLED_TOOLS: dict[str, bool] = {
    "get_product_by_id": True,
    "search_catalog": True,
    "check_membership_benefits": True,
    "get_user_by_email": True,
    "get_user_orders": True,
    "track_order": True,
    "cancel_order": True,
    "cancel_all_orders": True,
    "request_refund": True,
    "request_replacement": True,
    "update_shipping_address": True,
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
            "Queries products table by primary key product_id",
            "Returns price, stock count, rating, description, and hardware specs",
        ],
    },
    "search_catalog": {
        "category": "Catalog Operations",
        "tier": "Tier 0",
        "classes_used": ["SessionLocal", "Product"],
        "methods_performed": [
            "Performs case-insensitive ILIKE search across product name, brand, category, and description",
            "Filters optional max_price budget constraints",
            "Returns up to 8 top-rated matching products with SKUs and stock",
        ],
    },
    "check_membership_benefits": {
        "category": "Identity & Account",
        "tier": "Tier 0",
        "classes_used": ["SessionLocal", "User"],
        "methods_performed": [
            "Looks up customer membership tier (Standard or Prime)",
            "Returns exact return window, shipping speed, and warranty coverage rules",
        ],
    },
    "get_user_by_email": {
        "category": "Identity & Account",
        "tier": "Tier 1",
        "classes_used": ["SessionLocal", "User"],
        "methods_performed": [
            "Normalizes email address to lowercase",
            "Queries users table for verified customer profile",
            "Returns registered name, membership tier, and shipping address",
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
    "track_order": {
        "category": "Order Management",
        "tier": "Tier 1",
        "classes_used": ["SessionLocal", "Order", "Product"],
        "methods_performed": [
            "Looks up specific order_id owned by user_email",
            "Maps order status to clear delivery timeline guidance",
        ],
    },
    "cancel_order": {
        "category": "Order Management",
        "tier": "Tier 1",
        "classes_used": ["SessionLocal", "Order", "Ticket"],
        "methods_performed": [
            "Validates order ownership against user_email",
            "Enforces 'Processing' status gate before cancellation",
            "Auto-cancels orders <= $250.00 or raises a manager review ticket above $250.00",
        ],
    },
    "cancel_all_orders": {
        "category": "Order Management",
        "tier": "Tier 1",
        "classes_used": ["SessionLocal", "Order", "Ticket"],
        "methods_performed": [
            "Fetches all 'Processing' orders for user_email",
            "Immediately cancels eligible orders <= $250.00",
            "Creates a single consolidated Developer review ticket for any high-value orders > $250.00",
        ],
    },
    "request_refund": {
        "category": "Refunds & Returns",
        "tier": "Tier 1",
        "classes_used": ["SessionLocal", "Order", "Ticket"],
        "methods_performed": [
            "Verifies order ownership for user_email",
            "Creates an Open 'Refund Request' ticket with order_id and refund_amount in the Developer queue",
            "Returns Ticket ID so the customer knows our team is reviewing it",
        ],
    },
    "request_replacement": {
        "category": "Refunds & Returns",
        "tier": "Tier 1",
        "classes_used": ["SessionLocal", "Order", "Ticket"],
        "methods_performed": [
            "Verifies order ownership for user_email",
            "Raises a 'Replacement Request' ticket in the Developer queue for defective or damaged items",
        ],
    },
    "update_shipping_address": {
        "category": "Identity & Account",
        "tier": "Tier 1",
        "classes_used": ["SessionLocal", "User"],
        "methods_performed": [
            "Verifies customer account by user_email",
            "Updates shipping_address column in users table and commits transaction",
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


def search_catalog(query: str, max_price: float = 0.0) -> dict:
    """Search the ShopCore product catalog by keyword, category, or brand.

    Args:
        query: Keyword such as 'headphones', 'laptop', 'lamp', or 'Fitness'.
        max_price: Optional maximum price filter (pass 0 for no limit).
    """
    if err := _track_call("search_catalog"):
        return {"found": False, "error": err}

    db = SessionLocal()
    try:
        term = f"%{query.strip()}%"
        q = db.query(Product).filter(
            or_(
                Product.name.ilike(term),
                Product.category.ilike(term),
                Product.brand.ilike(term),
                Product.description.ilike(term),
            )
        )
        if max_price and max_price > 0:
            q = q.filter(Product.price <= max_price)
        items = q.order_by(Product.rating.desc()).limit(8).all()
        return {
            "count": len(items),
            "products": [
                {
                    "product_id": p.product_id,
                    "name": p.name,
                    "brand": p.brand,
                    "category": p.category,
                    "price": p.price,
                    "stock": p.stock,
                    "specs": p.specs,
                }
                for p in items
            ],
        }
    finally:
        db.close()


def check_membership_benefits(user_email: str = "") -> dict:
    """Check membership tier and return/shipping/warranty perks for a customer or compare Standard vs Prime.

    Args:
        user_email: Optional customer email address to look up their active tier.
    """
    if err := _track_call("check_membership_benefits"):
        return {"error": err}

    db = SessionLocal()
    try:
        active_tier = "Standard"
        if user_email and user_email.strip():
            user = db.query(User).filter(User.email == user_email.strip().lower()).first()
            if user:
                active_tier = user.tier
        return {
            "active_tier": active_tier,
            "Standard": {
                "annual_fee": "$0/yr",
                "return_window": "30 days from delivery ($5.99 return label fee)",
                "shipping": "Free ground shipping on orders $50+",
                "warranty": "1-year factory warranty",
            },
            "Prime": {
                "annual_fee": "$79/yr",
                "return_window": "45 days from delivery ($0.00 free return shipping)",
                "shipping": "Free 2-day express shipping on all orders",
                "warranty": "2-year extended hardware protection",
            },
        }
    finally:
        db.close()


def get_user_by_email(user_email: str) -> dict:
    """Verify a customer account and retrieve their name, membership tier, and shipping address.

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
            "shipping_address": user.shipping_address,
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


def track_order(user_email: str, order_id: str) -> dict:
    """Track the current delivery status and details of a specific order.

    Args:
        user_email: The customer's registered email address.
        order_id: The order ID (e.g. 'ORD-A1B2C3').
    """
    if err := _track_call("track_order"):
        return {"found": False, "error": err}

    db = SessionLocal()
    try:
        row = (
            db.query(Order, Product)
            .join(Product, Order.product_id == Product.product_id)
            .filter(Order.order_id == order_id.strip().upper(), Order.user_email == user_email.strip().lower())
            .first()
        )
        if not row:
            return {"found": False, "error": f"Order '{order_id}' was not found under your account."}
        o, p = row
        eta_notes = {
            "Processing": "Your order is being packed at our fulfillment center and ships within 24 hours.",
            "Shipped": "Your package is in transit with our courier partner and on its way to your address.",
            "Delivered": "Your package has been delivered.",
            "Cancelled": "This order was cancelled and no further shipment will occur.",
            "Refunded": "This order has been refunded.",
        }
        return {
            "found": True,
            "order_id": o.order_id,
            "product_id": o.product_id,
            "product_name": p.name,
            "quantity": o.quantity,
            "total_amount": o.total_amount,
            "status": o.status,
            "tracking_update": eta_notes.get(o.status, "Order status active."),
        }
    finally:
        db.close()


def cancel_order(user_email: str, order_id: str) -> dict:
    """Cancel a specific customer order if status is 'Processing' (auto-cancels <= $250, escalates > $250).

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
                "error": f"Order '{order.order_id}' is currently '{order.status}' and cannot be cancelled directly.",
            }

        if order.total_amount > 250.00:
            ticket = Ticket(
                user_email=clean_email,
                order_id=order.order_id,
                product_id=order.product_id,
                refund_amount=order.total_amount,
                channel="chat",
                priority="High",
                category="High-Value Cancellation Review",
                summary=f"Customer requested cancellation of high-value Order {order.order_id} (${order.total_amount:.2f}).",
                status="Open",
            )
            db.add(ticket)
            db.commit()
            db.refresh(ticket)
            return {
                "success": False,
                "escalated": True,
                "ticket_id": ticket.ticket_id,
                "message": f"Order {order.order_id} (${order.total_amount:.2f}) exceeds the $250 instant limit, so Ticket {ticket.ticket_id} was raised for immediate team approval.",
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


def cancel_all_orders(user_email: str) -> dict:
    """Cancel all eligible 'Processing' orders for a customer account and escalate any orders over $250.

    Args:
        user_email: The customer's registered email address.
    """
    if err := _track_call("cancel_all_orders"):
        return {"success": False, "error": err}

    db = SessionLocal()
    try:
        clean_email = user_email.strip().lower()
        orders = db.query(Order).filter(Order.user_email == clean_email).all()
        if not orders:
            return {"success": True, "cancelled_ids": [], "escalated_ids": [], "message": "No orders found on this account."}

        cancelled_ids = []
        escalated_orders = []
        skipped_shipped = []

        for o in orders:
            if o.status != "Processing":
                skipped_shipped.append(f"{o.order_id} ({o.status})")
                continue
            if o.total_amount <= 250.00:
                o.status = "Cancelled"
                cancelled_ids.append(o.order_id)
            else:
                escalated_orders.append(o)

        ticket_id = None
        if escalated_orders:
            total_esc = sum(o.total_amount for o in escalated_orders)
            esc_list = ", ".join(f"{o.order_id} (${o.total_amount:.2f})" for o in escalated_orders)
            ticket = Ticket(
                user_email=clean_email,
                order_id=escalated_orders[0].order_id,
                product_id=escalated_orders[0].product_id,
                refund_amount=round(total_esc, 2),
                channel="chat",
                priority="High",
                category="Bulk Cancellation Review",
                summary=f"Customer requested cancelling all orders. High-value Processing orders requiring review: {esc_list}.",
                status="Open",
            )
            db.add(ticket)
            db.flush()
            ticket_id = ticket.ticket_id

        db.commit()
        return {
            "success": True,
            "cancelled_ids": cancelled_ids,
            "escalated_order_ids": [o.order_id for o in escalated_orders],
            "ticket_id": ticket_id,
            "non_processing_orders": skipped_shipped,
        }
    finally:
        db.close()


def request_refund(user_email: str, order_id: str, reason: str = "Customer requested refund") -> dict:
    """Raise a refund approval ticket in the Developer section for a customer's order.

    Args:
        user_email: The customer's registered email address.
        order_id: The order ID to refund (e.g. 'ORD-A1B2C3').
        reason: Reason for requesting the refund.
    """
    if err := _track_call("request_refund"):
        return {"created": False, "error": err}

    db = SessionLocal()
    try:
        clean_email = user_email.strip().lower()
        clean_oid = order_id.strip().upper()
        order = db.query(Order).filter(Order.order_id == clean_oid, Order.user_email == clean_email).first()
        if not order:
            return {"created": False, "error": f"Order '{order_id}' was not found for '{user_email}'."}

        if order.status == "Refunded":
            return {"created": False, "error": f"Order '{order.order_id}' has already been refunded."}

        priority = "High" if order.total_amount > 250.00 else "Medium"
        ticket = Ticket(
            user_email=clean_email,
            order_id=order.order_id,
            product_id=order.product_id,
            refund_amount=order.total_amount,
            channel="chat",
            priority=priority,
            category="Refund Request",
            summary=f"Refund requested for Order {order.order_id} (${order.total_amount:.2f}, current status: {order.status}). Reason: {reason}",
            status="Open",
        )
        db.add(ticket)
        db.commit()
        db.refresh(ticket)
        return {
            "created": True,
            "ticket_id": ticket.ticket_id,
            "order_id": order.order_id,
            "refund_amount": order.total_amount,
            "status": "Open",
        }
    finally:
        db.close()


def request_replacement(user_email: str, order_id: str, issue_description: str = "Defective or damaged item") -> dict:
    """Create a replacement ticket in the Developer queue for a damaged or defective order item.

    Args:
        user_email: The customer's registered email address.
        order_id: The order ID needing replacement.
        issue_description: Short description of the defect or damage.
    """
    if err := _track_call("request_replacement"):
        return {"created": False, "error": err}

    db = SessionLocal()
    try:
        clean_email = user_email.strip().lower()
        order = db.query(Order).filter(Order.order_id == order_id.strip().upper(), Order.user_email == clean_email).first()
        if not order:
            return {"created": False, "error": f"Order '{order_id}' was not found for '{user_email}'."}

        ticket = Ticket(
            user_email=clean_email,
            order_id=order.order_id,
            product_id=order.product_id,
            channel="chat",
            priority="High",
            category="Replacement Request",
            summary=f"Replacement requested for Order {order.order_id} ({order.product_id}). Issue: {issue_description}",
            status="Open",
        )
        db.add(ticket)
        db.commit()
        db.refresh(ticket)
        return {
            "created": True,
            "ticket_id": ticket.ticket_id,
            "order_id": order.order_id,
            "product_id": order.product_id,
            "status": "Open",
        }
    finally:
        db.close()


def update_shipping_address(user_email: str, new_address: str) -> dict:
    """Update the default shipping address stored on a customer's account.

    Args:
        user_email: The customer's registered email address.
        new_address: The full updated street, city, and postal address.
    """
    if err := _track_call("update_shipping_address"):
        return {"updated": False, "error": err}

    db = SessionLocal()
    try:
        user = db.query(User).filter(User.email == user_email.strip().lower()).first()
        if not user:
            return {"updated": False, "error": f"Account '{user_email}' not found."}
        user.shipping_address = new_address.strip()
        db.commit()
        return {"updated": True, "email": user.email, "shipping_address": user.shipping_address}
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
    """Create a support ticket in the Developer queue for urgent safety, billing, or account issues.

    Args:
        category: Short issue category (e.g. 'Battery Hazard', 'Billing Dispute', 'Account Security').
        priority: Ticket urgency: 'Medium', 'High', or 'Urgent'.
        summary: Clear description of the issue and context for the developer.
        user_email: Optional customer email address if known (use '' if unknown).
        product_id: Optional related product SKU such as 'PRD-011' (use '' if unknown).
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
    search_catalog,
    check_membership_benefits,
    get_user_by_email,
    get_user_orders,
    track_order,
    cancel_order,
    cancel_all_orders,
    request_refund,
    request_replacement,
    update_shipping_address,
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