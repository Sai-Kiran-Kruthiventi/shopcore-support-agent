import hashlib
import uuid
from datetime import datetime, timezone
from sqlalchemy import create_engine, Column, String, Float, Integer, Text, DateTime, Boolean, ForeignKey
from sqlalchemy.orm import declarative_base, sessionmaker

DB_URL = "sqlite:///./store.db"

engine = create_engine(DB_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def gen_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:6].upper()}"


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def hash_password(raw_password: str) -> str:
    salted = f"shopcore_salt::{raw_password.strip()}"
    return hashlib.sha256(salted.encode("utf-8")).hexdigest()


class User(Base):
    __tablename__ = "users"

    email = Column(String, primary_key=True, index=True)
    name = Column(String, nullable=False)
    password_hash = Column(String, nullable=False)
    tier = Column(String, default="Standard")
    shipping_address = Column(String, default="742 Evergreen Terrace, Suite 200")
    created_at = Column(DateTime, default=utc_now)


class PasswordResetToken(Base):
    __tablename__ = "password_reset_tokens"

    token = Column(String, primary_key=True, index=True)
    user_email = Column(String, ForeignKey("users.email"), nullable=False, index=True)
    expires_at = Column(DateTime, nullable=False)
    used = Column(Boolean, default=False)


class Product(Base):
    __tablename__ = "products"

    product_id = Column(String, primary_key=True, index=True)
    name = Column(String, nullable=False)
    category = Column(String, nullable=False)
    brand = Column(String, nullable=False)
    price = Column(Float, nullable=False)
    rating = Column(Float, default=4.5)
    stock = Column(Integer, default=25)
    description = Column(Text, nullable=False)
    specs = Column(Text, nullable=False)


class Order(Base):
    __tablename__ = "orders"

    order_id = Column(String, primary_key=True, default=lambda: gen_id("ORD"))
    user_email = Column(String, ForeignKey("users.email"), nullable=False, index=True)
    product_id = Column(String, ForeignKey("products.product_id"), nullable=False)
    quantity = Column(Integer, default=1)
    total_amount = Column(Float, nullable=False)
    status = Column(String, default="Processing")
    created_at = Column(DateTime, default=utc_now)


class Ticket(Base):
    __tablename__ = "tickets"

    ticket_id = Column(String, primary_key=True, default=lambda: gen_id("TKT"))
    user_email = Column(String, ForeignKey("users.email"), nullable=True, index=True)
    order_id = Column(String, nullable=True)
    product_id = Column(String, nullable=True)
    refund_amount = Column(Float, nullable=True)
    channel = Column(String, default="chat")
    priority = Column(String, default="High")
    category = Column(String, nullable=False)
    summary = Column(Text, nullable=False)
    status = Column(String, default="Open")
    dev_notes = Column(Text, nullable=True)
    created_at = Column(DateTime, default=utc_now)


class AgentTrace(Base):
    __tablename__ = "agent_traces"

    trace_id = Column(String, primary_key=True, default=lambda: gen_id("TRC"))
    session_id = Column(String, index=True)
    channel = Column(String, default="chat")
    sender_type = Column(String, default="agent")
    user_email = Column(String, nullable=True)
    query = Column(Text, nullable=False)
    reply = Column(Text, nullable=False)
    tier = Column(String, default="Tier 0")
    thinking = Column(Text, nullable=True)
    tools_called = Column(Text, default="[]")
    sources = Column(Text, default="[]")
    input_tokens = Column(Integer, default=0)
    thinking_tokens = Column(Integer, default=0)
    output_tokens = Column(Integer, default=0)
    latency_ms = Column(Integer, default=0)
    eval_score = Column(Float, default=0.0)
    eval_reason = Column(Text, nullable=True)
    created_at = Column(DateTime, default=utc_now)


def init_db():
    Base.metadata.create_all(bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()