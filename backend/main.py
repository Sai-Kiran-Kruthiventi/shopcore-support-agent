import asyncio
import base64
import json
import os
import re
import smtplib
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from pathlib import Path
from typing import Optional

import edge_tts
from groq import Groq as GroqClient
from fastapi import FastAPI, HTTPException, Depends, UploadFile, File, Form, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlalchemy import literal_column
from sqlalchemy.orm import Session
from agno.os import AgentOS

from backend.database import (
    init_db, get_db, SessionLocal, User, Product, Order, Ticket, AgentTrace,
    PasswordResetToken, hash_password,
)
from backend.agent import support_agent, run_support_turn, run_benchmark_suite, PAUSED_AI_USERS
from backend.tools import ENABLED_TOOLS, get_tool_registry, execute_tool_manually
from backend.email_worker import (
    EMAIL_WORKER_STATE,
    poll_gmail_once,
    start_email_worker_background,
    _send_smtp_reply,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    with SessionLocal() as _db:
        if _db.query(Product).count() == 0:
            from backend.seed_data import seed_database
            seed_database()
    start_email_worker_background()
    yield


FRONTEND_DIR = Path(__file__).resolve().parents[1] / "frontend"
groq_audio_client = GroqClient()

app = FastAPI(
    title="ShopCore Commerce & AgentOS API",
    version="3.0.0",
    lifespan=lifespan,
)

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
    shipping_address: str = "742 Evergreen Terrace, Suite 200"


class LoginRequest(BaseModel):
    email: str
    password: str


class ForgotPasswordRequest(BaseModel):
    email: str


class ResetPasswordRequest(BaseModel):
    token: str
    new_password: str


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
    customer_reply: Optional[str] = None


class DevChatReplyRequest(BaseModel):
    user_email: str
    message: str


class DevToggleAIRequest(BaseModel):
    user_email: str
    paused: bool


class ToolToggleRequest(BaseModel):
    enabled: bool


class ToolTestRequest(BaseModel):
    args: dict = {}


class SendEmailRequest(BaseModel):
    to_email: str
    subject: str
    body: str


# --- Voice & Email Helpers ---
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


def _send_reset_email(to_email: str, user_name: str, reset_link: str) -> bool:
    support_email = os.getenv("SUPPORT_EMAIL", "").strip()
    app_password = os.getenv("SUPPORT_EMAIL_APP_PASSWORD", "").strip()
    if not support_email or not app_password:
        return False

    msg = EmailMessage()
    msg["From"] = f"ShopCore Account Security <{support_email}>"
    msg["To"] = to_email
    msg["Subject"] = "Reset your ShopCore password"
    msg.set_content(
        f"Hi {user_name},\n\n"
        f"We received a request to reset your ShopCore password. Click the secure link below to choose a new password:\n\n"
        f"{reset_link}\n\n"
        f"This link expires in 30 minutes. If you didn't request this, you can safely ignore this email.\n\n"
        f"Warm regards,\nShopCore Team"
    )
    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
        smtp.login(support_email, app_password)
        smtp.send_message(msg)
    return True


# ==========================================
# A. CUSTOMER AUTH, PASSWORD RESET & STORE APIs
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
        shipping_address=payload.shipping_address.strip() or "742 Evergreen Terrace, Suite 200",
    )
    db.add(user)
    db.commit()
    return {"email": user.email, "name": user.name, "tier": user.tier, "shipping_address": user.shipping_address}


@app.post("/api/auth/login")
def auth_login(payload: LoginRequest, db: Session = Depends(get_db)):
    clean_email = payload.email.strip().lower()
    user = db.query(User).filter(User.email == clean_email).first()
    if not user or user.password_hash != hash_password(payload.password):
        raise HTTPException(status_code=401, detail="Invalid email or password.")
    return {"email": user.email, "name": user.name, "tier": user.tier, "shipping_address": user.shipping_address}


@app.post("/api/auth/forgot-password")
async def auth_forgot_password(payload: ForgotPasswordRequest, request: Request, db: Session = Depends(get_db)):
    clean_email = payload.email.strip().lower()
    user = db.query(User).filter(User.email == clean_email).first()
    if not user:
        raise HTTPException(status_code=404, detail="No ShopCore account found with that email address.")

    raw_token = uuid.uuid4().hex
    reset_row = PasswordResetToken(
        token=raw_token,
        user_email=clean_email,
        expires_at=datetime.now(timezone.utc) + timedelta(minutes=30),
        used=False,
    )
    db.add(reset_row)
    db.commit()

    base_url = str(request.base_url).rstrip("/")
    reset_link = f"{base_url}/reset-password?token={raw_token}"

    emailed = False
    try:
        emailed = await asyncio.to_thread(_send_reset_email, clean_email, user.name, reset_link)
    except Exception:
        emailed = False

    return {
        "sent": True,
        "emailed_via_gmail": emailed,
        "message": (
            f"Password reset email sent to {clean_email}! Check your inbox."
            if emailed
            else f"Reset link generated for {clean_email} (configure SUPPORT_EMAIL in .env to send via Gmail)."
        ),
        "reset_link": reset_link,
    }


@app.post("/api/auth/reset-password")
def auth_reset_password(payload: ResetPasswordRequest, db: Session = Depends(get_db)):
    if len(payload.new_password.strip()) < 4:
        raise HTTPException(status_code=400, detail="New password must be at least 4 characters.")

    row = db.query(PasswordResetToken).filter(PasswordResetToken.token == payload.token.strip()).first()
    if not row or row.used:
        raise HTTPException(status_code=400, detail="This password reset link is invalid or has already been used.")

    expires = row.expires_at
    if expires.tzinfo is None:
        expires = expires.replace(tzinfo=timezone.utc)
    if datetime.now(timezone.utc) > expires:
        raise HTTPException(status_code=400, detail="This password reset link has expired.")

    user = db.query(User).filter(User.email == row.user_email).first()
    if not user:
        raise HTTPException(status_code=404, detail="User account not found.")

    user.password_hash = hash_password(payload.new_password)
    row.used = True
    db.commit()
    return {"success": True, "email": user.email, "message": "Password updated successfully. You can now sign in."}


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
        {"email": u.email, "name": u.name, "tier": u.tier, "shipping_address": u.shipping_address}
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
            "brand": p.brand,
            "category": p.category,
            "specs": p.specs,
            "unit_price": p.price,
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
        raise HTTPException(status_code=400, detail="Bag is empty.")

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


@app.get("/api/support/sessions")
def get_support_sessions(user_email: str):
    """Lists non-email chat/voice sessions for the customer portal's left history sidebar."""
    clean_email = user_email.strip().lower()
    db = SessionLocal()
    try:
        rows = (
            db.query(literal_column("rowid").label("row_num"), AgentTrace)
            .filter(
                AgentTrace.user_email == clean_email,
                AgentTrace.channel != "email",
            )
            .order_by(literal_column("rowid").asc())
            .all()
        )
        sessions_map: dict[str, dict] = {}
        for row_num, r in rows:
            sid = r.session_id or f"trace-{row_num}"
            if sid not in sessions_map:
                first_q = (r.query or "Support Conversation").strip()
                title = first_q[:46] + ("..." if len(first_q) > 46 else "")
                sessions_map[sid] = {
                    "session_id": sid,
                    "title": title,
                    "channel": (r.channel or "chat").upper(),
                    "turn_count": 0,
                    "last_row_num": row_num,
                }
            sessions_map[sid]["turn_count"] += 1
            sessions_map[sid]["last_row_num"] = row_num

        sessions = sorted(
            sessions_map.values(),
            key=lambda s: s["last_row_num"],
            reverse=True,
        )
        return {"sessions": sessions}
    finally:
        db.close()


@app.get("/api/support/history")
def get_support_history(
    user_email: str,
    session_id: str | None = None,
    exclude_email: bool = False,
):
    """Fetches message history strictly in insertion order (oldest top, newest bottom)."""
    clean_email = user_email.strip().lower()
    db = SessionLocal()
    try:
        q = db.query(AgentTrace).filter(AgentTrace.user_email == clean_email)
        if exclude_email:
            q = q.filter(AgentTrace.channel != "email")
        if session_id:
            q = q.filter(AgentTrace.session_id == session_id)

        rows = q.order_by(literal_column("rowid").asc()).all()
        messages = [
            {
                "trace_id": r.trace_id,
                "session_id": r.session_id,
                "channel": r.channel,
                "sender_type": r.sender_type,
                "query": r.query,
                "reply": r.reply,
            }
            for r in rows
        ]
        return {"messages": messages}
    finally:
        db.close()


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
    if len(audio_bytes) < 900:
        return {"skipped": True, "reason": "Audio too short"}

    try:
        transcription = await asyncio.to_thread(
            groq_audio_client.audio.transcriptions.create,
            file=(audio.filename or "turn.webm", audio_bytes),
            model="whisper-large-v3-turbo",
            language="en",
        )
    except Exception:
        return {"skipped": True, "reason": "Could not decode audio chunk"}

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
# B. DEVELOPER SIDE APIs (Chats, Takeover, Tickets, Tools & SMTP)
# ==========================================

@app.get("/api/dev/conversations")
def dev_list_conversations(db: Session = Depends(get_db)):
    """Returns all customers who have interacted with support, ordered by latest activity."""
    rows = db.query(AgentTrace).order_by(literal_column("rowid").desc()).all()
    users_map = {u.email: u for u in db.query(User).all()}
    grouped: dict[str, dict] = {}

    for r in rows:
        key = r.user_email or "guest@shopcore.local"
        if key not in grouped:
            u = users_map.get(key)
            grouped[key] = {
                "user_email": key,
                "user_name": u.name if u else "Guest Visitor",
                "tier": u.tier if u else "Guest",
                "last_message": r.reply or r.query,
                "last_channel": r.channel,
                "last_time": r.created_at.isoformat() if r.created_at else "",
                "message_count": 0,
                "ai_paused": key in PAUSED_AI_USERS,
            }
        grouped[key]["message_count"] += 1

    return list(grouped.values())


@app.get("/api/dev/conversations/{user_email}")
def dev_get_conversation_thread(user_email: str, db: Session = Depends(get_db)):
    """Returns full conversation strictly in insertion order so new developer replies appear at the bottom."""
    clean_email = user_email.strip().lower()
    query = db.query(AgentTrace)
    if clean_email == "guest@shopcore.local":
        query = query.filter(AgentTrace.user_email.is_(None))
    else:
        query = query.filter(AgentTrace.user_email == clean_email)

    rows = query.order_by(literal_column("rowid").asc()).all()
    return {
        "user_email": clean_email,
        "ai_paused": clean_email in PAUSED_AI_USERS,
        "messages": [
            {
                "trace_id": r.trace_id,
                "channel": r.channel,
                "sender_type": r.sender_type or "agent",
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
                "created_at": r.created_at.isoformat() if r.created_at else "",
            }
            for r in rows
        ],
    }


@app.post("/api/dev/conversations/toggle-ai")
def dev_toggle_ai_for_user(payload: DevToggleAIRequest):
    clean_email = payload.user_email.strip().lower()
    if payload.paused:
        PAUSED_AI_USERS.add(clean_email)
    else:
        PAUSED_AI_USERS.discard(clean_email)
    return {"user_email": clean_email, "ai_paused": clean_email in PAUSED_AI_USERS}


@app.post("/api/dev/conversations/reply")
def dev_send_direct_reply(payload: DevChatReplyRequest, db: Session = Depends(get_db)):
    clean_email = payload.user_email.strip().lower()
    if not payload.message.strip():
        raise HTTPException(status_code=400, detail="Reply cannot be empty.")

    target_user = None if clean_email == "guest@shopcore.local" else clean_email

    # Attach developer takeover message to the customer's most recent active chat/voice session
    latest_chat = (
        db.query(AgentTrace)
        .filter(
            AgentTrace.user_email == target_user,
            AgentTrace.channel != "email",
        )
        .order_by(literal_column("rowid").desc())
        .first()
    )
    active_session_id = latest_chat.session_id if latest_chat and latest_chat.session_id else f"dev-{clean_email}"

    trace = AgentTrace(
        session_id=active_session_id,
        channel="chat",
        sender_type="developer",
        user_email=target_user,
        query="",
        reply=payload.message.strip(),
        tier="Developer Reply",
        thinking="Sent directly by human developer.",
        eval_score=1.0,
        eval_reason="Human developer message.",
        created_at=datetime.now(timezone.utc),
    )
    db.add(trace)
    db.commit()
    db.refresh(trace)
    return {"sent": True, "trace_id": trace.trace_id, "reply": trace.reply}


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
            "order_id": t.order_id,
            "product_id": t.product_id,
            "refund_amount": t.refund_amount,
            "channel": t.channel,
            "priority": t.priority,
            "category": t.category,
            "summary": t.summary,
            "status": t.status,
            "dev_notes": t.dev_notes,
            "created_at": t.created_at.isoformat() if t.created_at else "",
        }
        for t in db.query(Ticket).order_by(literal_column("rowid").desc()).all()
    ]


@app.patch("/api/dev/tickets/{ticket_id}")
async def dev_resolve_ticket(ticket_id: str, payload: TicketResolveRequest, db: Session = Depends(get_db)):
    ticket = db.query(Ticket).filter(Ticket.ticket_id == ticket_id.strip().upper()).first()
    if not ticket:
        raise HTTPException(status_code=404, detail="Ticket not found.")

    ticket.status = payload.status
    if payload.dev_notes is not None:
        ticket.dev_notes = payload.dev_notes

    if ticket.order_id and "refund" in ticket.category.lower() and payload.status in {"Approved", "Resolved"}:
        order = db.query(Order).filter(Order.order_id == ticket.order_id).first()
        if order:
            order.status = "Refunded"

    if ticket.user_email and payload.customer_reply and payload.customer_reply.strip():
        reply_text = payload.customer_reply.strip()
        if (ticket.channel or "").lower() == "email":
            support_email = os.getenv("SUPPORT_EMAIL", "").strip()
            app_password = os.getenv("SUPPORT_EMAIL_APP_PASSWORD", "").strip()
            if support_email and app_password:
                try:
                    await asyncio.to_thread(
                        _send_smtp_reply,
                        support_email,
                        app_password,
                        ticket.user_email,
                        f"Re: ShopCore Support Update ({ticket.ticket_id})",
                        reply_text,
                    )
                except Exception:
                    pass
            db.add(AgentTrace(
                session_id=f"email-{ticket.user_email}",
                channel="email",
                sender_type="developer",
                user_email=ticket.user_email,
                query="",
                reply=reply_text,
                tier="Developer Update",
                thinking=f"Developer resolved email ticket {ticket.ticket_id} and sent email update.",
                eval_score=1.0,
                eval_reason="Developer resolution update.",
                created_at=datetime.now(timezone.utc),
            ))
        else:
            latest_chat = (
                db.query(AgentTrace)
                .filter(
                    AgentTrace.user_email == ticket.user_email,
                    AgentTrace.channel != "email",
                )
                .order_by(literal_column("rowid").desc())
                .first()
            )
            target_sid = latest_chat.session_id if latest_chat and latest_chat.session_id else f"ticket-{ticket.ticket_id}"
            db.add(AgentTrace(
                session_id=target_sid,
                channel="chat",
                sender_type="developer",
                user_email=ticket.user_email,
                query="",
                reply=reply_text,
                tier="Developer Update",
                thinking=f"Developer resolved ticket {ticket.ticket_id} and notified customer.",
                eval_score=1.0,
                eval_reason="Developer resolution update.",
                created_at=datetime.now(timezone.utc),
            ))

    db.commit()
    return {"ticket_id": ticket.ticket_id, "status": ticket.status}


@app.get("/api/dev/traces")
def dev_list_traces(limit: int = 50, db: Session = Depends(get_db)):
    rows = db.query(AgentTrace).order_by(literal_column("rowid").desc()).limit(limit).all()
    return [
        {
            "trace_id": r.trace_id,
            "session_id": r.session_id,
            "channel": r.channel,
            "sender_type": r.sender_type or "agent",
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
            "created_at": r.created_at.isoformat() if r.created_at else "",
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


@app.post("/api/dev/send-email")
async def dev_send_smtp_email(payload: SendEmailRequest):
    """Direct SMTP endpoint for testing outgoing emails from Postman."""
    support_email = os.getenv("SUPPORT_EMAIL", "").strip()
    app_password = os.getenv("SUPPORT_EMAIL_APP_PASSWORD", "").strip()
    if not support_email or not app_password:
        raise HTTPException(
            status_code=400,
            detail="SUPPORT_EMAIL or SUPPORT_EMAIL_APP_PASSWORD is missing in .env",
        )
    try:
        await asyncio.to_thread(
            _send_smtp_reply,
            support_email,
            app_password,
            payload.to_email.strip(),
            payload.subject.strip(),
            payload.body.strip(),
        )
        return {
            "sent": True,
            "from": support_email,
            "to": payload.to_email.strip(),
            "subject": payload.subject.strip(),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"SMTP send failed: {exc}")


# ==========================================
# C. ALL WEBPAGE ROUTES
# ==========================================

@app.get("/")
@app.get("/store")
def serve_customer_store():
    return FileResponse(FRONTEND_DIR / "store.html")


@app.get("/orders")
def serve_customer_orders():
    return FileResponse(FRONTEND_DIR / "orders.html")


@app.get("/reset-password")
def serve_reset_password():
    return FileResponse(FRONTEND_DIR / "reset_password.html")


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