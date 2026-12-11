import asyncio
import base64
import json
import re
from pathlib import Path
from typing import Optional

import edge_tts
from groq import Groq as GroqClient
from fastapi import FastAPI, HTTPException, Depends, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session
from agno.os import AgentOS

from backend.database import init_db, get_db, User, Product, Order, Ticket, AgentTrace, hash_password
from backend.agent import support_agent, run_support_turn, run_benchmark_suite
from backend.tools import ENABLED_TOOLS, get_tool_registry, execute_tool_manually
from backend.email_worker import EMAIL_WORKER_STATE, poll_gmail_once, start_email_worker_background

init_db()
start_email_worker_background()

FRONTEND_DIR = Path(__file__).resolve().parents[1] / "frontend"
groq_audio_client = GroqClient()

app = FastAPI(title="ShopCore Commerce & AgentOS API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Pydantic Request Schemas ---
class SignupRequest(BaseModel):
    name: str
    email: str
    password: str
    tier: str = "Standard"


class LoginRequest(BaseModel):
    email: str
    password: str


class CartItem(BaseModel):
    product_id: str
    quantity: int = 1


class CheckoutRequest(BaseModel):
    user_email: str
    items: list[CartItem]


class OrderStatusRequest(BaseModel):
    status: str


class SupportQueryRequest(BaseModel):
    query: str
    session_id: str
    channel: str = "chat"
    user_email: Optional[str] = None
    product_id: Optional[str] = None


class TicketResolveRequest(BaseModel):
    status: str = "Resolved"
    dev_notes: Optional[str] = None


class ToolToggleRequest(BaseModel):
    enabled: bool


class ToolTestRequest(BaseModel):
    args: dict = {}


# --- Voice Audio Helpers ---
def _clean_for_speech(text: str) -> str:
    text = re.sub(r"[*#`_~]", "", text)
    return re.sub(r"\s+", " ", text).strip()


async def _synthesize_speech(text: str, voice: str = "en-US-AndrewNeural") -> bytes:
    communicate = edge_tts.Communicate(_clean_for_speech(text), voice)
    chunks = bytearray()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            chunks.extend(chunk["data"])
    return bytes(chunks)


# ==========================================
# A. CUSTOMER AUTH & STOREFRONT APIs
# ==========================================

@app.post("/api/auth/signup")
def auth_signup(payload: SignupRequest, db: Session = Depends(get_db)):
    clean_email = payload.email.strip().lower()
    if len(payload.password.strip()) < 4:
        raise HTTPException(status_code=400, detail="Password must be at least 4 characters.")
    if db.query(User).filter(User.email == clean_email).first():
        raise HTTPException(status_code=400, detail="An account with this email already exists.")

    user = User(
        email=clean_email,
        name=payload.name.strip(),
        password_hash=hash_password(payload.password),
        tier=payload.tier if payload.tier in {"Standard", "Prime"} else "Standard",
    )
    db.add(user)
    db.commit()
    return {"email": user.email, "name": user.name, "tier": user.tier}


@app.post("/api/auth/login")
def auth_login(payload: LoginRequest, db: Session = Depends(get_db)):
    clean_email = payload.email.strip().lower()
    user = db.query(User).filter(User.email == clean_email).first()
    if not user or user.password_hash != hash_password(payload.password):
        raise HTTPException(status_code=401, detail="Invalid email or password.")
    return {"email": user.email, "name": user.name, "tier": user.tier}


@app.get("/api/products")
def list_products(
    category: Optional[str] = None,
    brand: Optional[str] = None,
    min_price: Optional[float] = None,
    max_price: Optional[float] = None,
    min_rating: Optional[float] = None,
    in_stock: bool = False,
    q: Optional[str] = None,
    sort: str = "featured",
    db: Session = Depends(get_db),
):
    query = db.query(Product)
    if category and category != "All":
        query = query.filter(Product.category == category)
    if brand and brand != "All":
        query = query.filter(Product.brand == brand)
    if min_price is not None:
        query = query.filter(Product.price >= min_price)
    if max_price is not None:
        query = query.filter(Product.price <= max_price)
    if min_rating is not None:
        query = query.filter(Product.rating >= min_rating)
    if in_stock:
        query = query.filter(Product.stock > 0)
    if q and q.strip():
        term = f"%{q.strip()}%"
        query = query.filter(
            Product.name.ilike(term)
            | Product.product_id.ilike(term)
            | Product.brand.ilike(term)
            | Product.description.ilike(term)
        )

    if sort == "price_asc":
        query = query.order_by(Product.price.asc())
    elif sort == "price_desc":
        query = query.order_by(Product.price.desc())
    elif sort == "rating_desc":
        query = query.order_by(Product.rating.desc())
    else:
        query = query.order_by(Product.product_id.asc())

    return [
        {
            "product_id": p.product_id,
            "name": p.name,
            "category": p.category,
            "brand": p.brand,
            "price": p.price,
            "rating": p.rating,
            "stock": p.stock,
            "description": p.description,
            "specs": p.specs,
        }
        for p in query.all()
    ]


@app.get("/api/users")
def list_users(db: Session = Depends(get_db)):
    return [
        {"email": u.email, "name": u.name, "tier": u.tier}
        for u in db.query(User).order_by(User.name.asc()).all()
    ]


@app.get("/api/orders")
def list_orders(user_email: Optional[str] = None, db: Session = Depends(get_db)):
    query = db.query(Order, Product).join(Product, Order.product_id == Product.product_id)
    if user_email:
        query = query.filter(Order.user_email == user_email.strip().lower())
    rows = query.order_by(Order.created_at.desc()).all()
    return [
        {
            "order_id": o.order_id,
            "user_email": o.user_email,
            "product_id": o.product_id,
            "product_name": p.name,
            "category": p.category,
            "quantity": o.quantity,
            "total_amount": o.total_amount,
            "status": o.status,
            "created_at": o.created_at.isoformat(),
        }
        for o, p in rows
    ]


@app.post("/api/orders/checkout")
def checkout_orders(payload: CheckoutRequest, db: Session = Depends(get_db)):
    clean_email = payload.user_email.strip().lower()
    user = db.query(User).filter(User.email == clean_email).first()
    if not user:
        raise HTTPException(status_code=404, detail="Customer account not found.")
    if not payload.items:
        raise HTTPException(status_code=400, detail="Cart is empty.")

    created_ids = []
    for item in payload.items:
        prod = db.query(Product).filter(Product.product_id == item.product_id.strip().upper()).first()
        if not prod or prod.stock < item.quantity:
            raise HTTPException(status_code=400, detail=f"Insufficient stock for {item.product_id}.")
        prod.stock -= item.quantity
        order = Order(
            user_email=clean_email,
            product_id=prod.product_id,
            quantity=item.quantity,
            total_amount=round(prod.price * item.quantity, 2),
            status="Processing",
        )
        db.add(order)
        db.flush()
        created_ids.append(order.order_id)

    db.commit()
    return {"placed_count": len(created_ids), "order_ids": created_ids}


@app.post("/api/support/query")
async def support_query(payload: SupportQueryRequest):
    if not payload.query.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty.")
    return await asyncio.to_thread(
        run_support_turn,
        query=payload.query,
        session_id=payload.session_id,
        channel=payload.channel,
        user_email=payload.user_email,
        product_id=payload.product_id,
    )


@app.post("/api/support/voice-turn")
async def support_voice_turn(
    audio: UploadFile = File(...),
    session_id: str = Form(...),
    user_email: Optional[str] = Form(None),
    product_id: Optional[str] = Form(None),
):
    audio_bytes = await audio.read()
    if len(audio_bytes) < 1200:
        return {"skipped": True, "reason": "Audio too short"}

    transcription = await asyncio.to_thread(
        groq_audio_client.audio.transcriptions.create,
        file=(audio.filename or "turn.webm", audio_bytes),
        model="whisper-large-v3-turbo",
        language="en",
    )
    user_text = (transcription.text or "").strip()
    if not user_text:
        return {"skipped": True, "reason": "No speech detected"}

    result = await asyncio.to_thread(
        run_support_turn,
        query=user_text,
        session_id=session_id,
        channel="voice",
        user_email=user_email,
        product_id=product_id,
    )

    mp3_bytes = await _synthesize_speech(result["reply"])
    audio_b64 = base64.b64encode(mp3_bytes).decode("utf-8")

    return {
        "skipped": False,
        "transcript": user_text,
        "tier": result["tier"],
        "reply": result["reply"],
        "audio_base64": audio_b64,
    }


# ==========================================
# B. DEVELOPER SIDE APIs (Ops, Evals, Email & Tools)
# ==========================================

@app.patch("/api/dev/orders/{order_id}")
def dev_update_order(order_id: str, payload: OrderStatusRequest, db: Session = Depends(get_db)):
    order = db.query(Order).filter(Order.order_id == order_id.strip().upper()).first()
    if not order:
        raise HTTPException(status_code=404, detail="Order not found.")
    order.status = payload.status
    db.commit()
    return {"order_id": order.order_id, "status": order.status}


@app.get("/api/dev/tickets")
def dev_list_tickets(db: Session = Depends(get_db)):
    return [
        {
            "ticket_id": t.ticket_id,
            "user_email": t.user_email,
            "product_id": t.product_id,
            "channel": t.channel,
            "priority": t.priority,
            "category": t.category,
            "summary": t.summary,
            "status": t.status,
            "dev_notes": t.dev_notes,
            "created_at": t.created_at.isoformat(),
        }
        for t in db.query(Ticket).order_by(Ticket.created_at.desc()).all()
    ]


@app.patch("/api/dev/tickets/{ticket_id}")
def dev_resolve_ticket(ticket_id: str, payload: TicketResolveRequest, db: Session = Depends(get_db)):
    ticket = db.query(Ticket).filter(Ticket.ticket_id == ticket_id.strip().upper()).first()
    if not ticket:
        raise HTTPException(status_code=404, detail="Ticket not found.")
    ticket.status = payload.status
    if payload.dev_notes is not None:
        ticket.dev_notes = payload.dev_notes
    db.commit()
    return {"ticket_id": ticket.ticket_id, "status": ticket.status}


@app.get("/api/dev/traces")
def dev_list_traces(limit: int = 50, db: Session = Depends(get_db)):
    rows = db.query(AgentTrace).order_by(AgentTrace.created_at.desc()).limit(limit).all()
    return [
        {
            "trace_id": r.trace_id,
            "session_id": r.session_id,
            "channel": r.channel,
            "user_email": r.user_email,
            "query": r.query,
            "reply": r.reply,
            "tier": r.tier,
            "thinking": r.thinking,
            "tools_called": json.loads(r.tools_called or "[]"),
            "sources": json.loads(r.sources or "[]"),
            "input_tokens": r.input_tokens,
            "thinking_tokens": r.thinking_tokens,
            "output_tokens": r.output_tokens,
            "latency_ms": r.latency_ms,
            "eval_score": r.eval_score,
            "eval_reason": r.eval_reason,
            "created_at": r.created_at.isoformat(),
        }
        for r in rows
    ]


@app.get("/api/dev/tools")
def dev_get_tools():
    return get_tool_registry()


@app.post("/api/dev/tools/{tool_name}/toggle")
def dev_toggle_tool(tool_name: str, payload: ToolToggleRequest):
    if tool_name not in ENABLED_TOOLS:
        raise HTTPException(status_code=404, detail="Tool not found.")
    ENABLED_TOOLS[tool_name] = payload.enabled
    return {"tool_name": tool_name, "enabled": ENABLED_TOOLS[tool_name]}


@app.post("/api/dev/tools/{tool_name}/test")
def dev_test_tool(tool_name: str, payload: ToolTestRequest):
    return execute_tool_manually(tool_name, payload.args)


@app.post("/api/dev/benchmarks")
async def dev_run_benchmarks():
    return await asyncio.to_thread(run_benchmark_suite)


@app.get("/api/dev/email-status")
def dev_email_status():
    return EMAIL_WORKER_STATE


@app.post("/api/dev/email-poll")
async def dev_email_poll_now():
    return await asyncio.to_thread(poll_gmail_once)


# ==========================================
# C. THREE SEPARATE WEBPAGES
# ==========================================

@app.get("/")
@app.get("/store")
def serve_customer_store():
    return FileResponse(FRONTEND_DIR / "store.html")


@app.get("/developer")
@app.get("/dev")
def serve_developer_portal():
    return FileResponse(FRONTEND_DIR / "developer.html")


@app.get("/tools")
def serve_tools_directory():
    return FileResponse(FRONTEND_DIR / "tools.html")


# ==========================================
# D. AGNO AGENT OS INTEGRATION
# ==========================================

agent_os = AgentOS(
    agents=[support_agent],
    base_app=app,
    on_route_conflict="preserve_base_app",
)
app = agent_os.get_app()

if __name__ == "__main__":
    agent_os.serve(app="backend.main:app", port=7777, reload=True)