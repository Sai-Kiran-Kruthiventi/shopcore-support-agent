import email
import imaplib
import os
import re
import smtplib
import threading
import time
from datetime import datetime, timezone
from email.header import decode_header
from email.message import EmailMessage
from email.utils import parseaddr
from dotenv import load_dotenv

from backend.agent import run_support_turn

load_dotenv()

IMAP_HOST = "imap.gmail.com"
SMTP_HOST = "smtp.gmail.com"
SMTP_PORT = 465
POLL_INTERVAL_SECONDS = 20

EMAIL_WORKER_STATE = {
    "configured": False,
    "running": False,
    "support_email": None,
    "processed_count": 0,
    "last_checked": None,
    "last_error": None,
}


def _decode_mime(raw_val: str | None) -> str:
    if not raw_val:
        return ""
    parts = decode_header(raw_val)
    decoded = []
    for text, charset in parts:
        if isinstance(text, bytes):
            decoded.append(text.decode(charset or "utf-8", errors="replace"))
        else:
            decoded.append(text)
    return "".join(decoded).strip()


def _extract_plain_body(msg: email.message.Message) -> str:
    if msg.is_multipart():
        for part in msg.walk():
            if part.get_content_type() == "text/plain" and "attachment" not in str(part.get("Content-Disposition", "")):
                payload = part.get_payload(decode=True)
                if payload:
                    return payload.decode(part.get_content_charset() or "utf-8", errors="replace").strip()
    else:
        payload = msg.get_payload(decode=True)
        if payload:
            return payload.decode(msg.get_content_charset() or "utf-8", errors="replace").strip()
    return ""


def _parse_agent_email_reply(reply_text: str, original_subject: str) -> tuple[str, str]:
    lines = reply_text.strip().splitlines()
    subject = f"Re: {original_subject}" if original_subject else "ShopCore Support Response"
    body = reply_text.strip()

    if lines and lines[0].lower().startswith("subject:"):
        parsed_sub = lines[0].split(":", 1)[1].strip()
        if parsed_sub:
            subject = parsed_sub
        body = "\n".join(lines[1:]).strip()
    return subject, body


def _send_gmail_reply(
    support_email: str,
    app_password: str,
    to_email: str,
    subject: str,
    body: str,
    in_reply_to: str | None = None,
):
    reply = EmailMessage()
    reply["From"] = f"ShopCore Support <{support_email}>"
    reply["To"] = to_email
    reply["Subject"] = subject
    if in_reply_to:
        reply["In-Reply-To"] = in_reply_to
        reply["References"] = in_reply_to
    reply.set_content(body)

    with smtplib.SMTP_SSL(SMTP_HOST, SMTP_PORT) as smtp:
        smtp.login(support_email, app_password)
        smtp.send_message(reply)


def poll_gmail_once() -> dict:
    """Checks Gmail INBOX for unread customer emails, runs the agent, and sends real replies."""
    support_email = os.getenv("SUPPORT_EMAIL", "").strip()
    app_password = os.getenv("SUPPORT_EMAIL_APP_PASSWORD", "").strip()

    if not support_email or not app_password:
        EMAIL_WORKER_STATE["configured"] = False
        return {"configured": False, "processed": 0}

    EMAIL_WORKER_STATE["configured"] = True
    EMAIL_WORKER_STATE["support_email"] = support_email
    EMAIL_WORKER_STATE["last_checked"] = datetime.now(timezone.utc).isoformat()
    processed_now = 0

    try:
        mail = imaplib.IMAP4_SSL(IMAP_HOST)
        mail.login(support_email, app_password)
        mail.select("INBOX")

        status, data = mail.search(None, "UNSEEN")
        if status == "OK" and data and data[0]:
            for num in data[0].split():
                _, msg_data = mail.fetch(num, "(RFC822)")
                raw_bytes = msg_data[0][1]
                msg = email.message_from_bytes(raw_bytes)

                sender_email = parseaddr(msg.get("From", ""))[1].strip().lower()
                if not sender_email or sender_email == support_email.lower() or "mailer-daemon" in sender_email:
                    mail.store(num, "+FLAGS", "\\Seen")
                    continue

                orig_subject = _decode_mime(msg.get("Subject", ""))
                body_text = _extract_plain_body(msg)
                msg_id = msg.get("Message-ID")

                sku_match = re.search(r"\bPRD-\d{3}\b", f"{orig_subject} {body_text}", flags=re.IGNORECASE)
                detected_pid = sku_match.group(0).upper() if sku_match else None

                result = run_support_turn(
                    query=f"Subject: {orig_subject}\n\n{body_text}",
                    session_id=f"gmail-{sender_email}",
                    channel="email",
                    user_email=sender_email,
                    product_id=detected_pid,
                )

                reply_subject, reply_body = _parse_agent_email_reply(result["reply"], orig_subject)
                _send_gmail_reply(
                    support_email=support_email,
                    app_password=app_password,
                    to_email=sender_email,
                    subject=reply_subject,
                    body=reply_body,
                    in_reply_to=msg_id,
                )

                mail.store(num, "+FLAGS", "\\Seen")
                processed_now += 1
                EMAIL_WORKER_STATE["processed_count"] += 1

        mail.logout()
        EMAIL_WORKER_STATE["last_error"] = None
    except Exception as exc:
        EMAIL_WORKER_STATE["last_error"] = str(exc)

    return {"configured": True, "processed": processed_now, "error": EMAIL_WORKER_STATE["last_error"]}


def start_email_worker_background():
    """Starts the non-blocking Gmail polling daemon thread if credentials exist in .env."""
    support_email = os.getenv("SUPPORT_EMAIL", "").strip()
    app_password = os.getenv("SUPPORT_EMAIL_APP_PASSWORD", "").strip()
    if not support_email or not app_password:
        EMAIL_WORKER_STATE["configured"] = False
        EMAIL_WORKER_STATE["running"] = False
        return

    if EMAIL_WORKER_STATE["running"]:
        return

    EMAIL_WORKER_STATE["configured"] = True
    EMAIL_WORKER_STATE["running"] = True
    EMAIL_WORKER_STATE["support_email"] = support_email

    def _loop():
        while EMAIL_WORKER_STATE["running"]:
            poll_gmail_once()
            time.sleep(POLL_INTERVAL_SECONDS)

    thread = threading.Thread(target=_loop, daemon=True, name="ShopCoreGmailWorker")
    thread.start()