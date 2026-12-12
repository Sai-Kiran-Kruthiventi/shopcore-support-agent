import asyncio
import email
from email.header import decode_header
from email.message import EmailMessage
from email.utils import parseaddr
import imaplib
import os
import re
import smtplib
from datetime import datetime, timezone
from dotenv import load_dotenv

from backend.agent import run_support_turn

load_dotenv()

IMAP_HOST = "imap.gmail.com"
SMTP_HOST = "smtp.gmail.com"
SMTP_PORT = 465

EMAIL_WORKER_STATE = {
    "configured": False,
    "running": False,
    "support_email": "",
    "processed_count": 0,
    "last_checked": None,
    "last_error": None,
}

# Ignore automated system notifications, newsletters, and no-reply senders
IGNORED_SENDER_PREFIXES = (
    "no-reply",
    "noreply",
    "do-not-reply",
    "donotreply",
    "mailer-daemon",
    "postmaster",
    "notifications",
    "newsletter",
    "updates@",
)


def _decode_mime_words(raw_val: str | None) -> str:
    if not raw_val:
        return ""
    parts = decode_header(raw_val)
    decoded = []
    for text, enc in parts:
        if isinstance(text, bytes):
            decoded.append(text.decode(enc or "utf-8", errors="replace"))
        else:
            decoded.append(text)
    return "".join(decoded).strip()


def _extract_plain_body(msg: email.message.Message) -> str:
    if msg.is_multipart():
        for part in msg.walk():
            ctype = part.get_content_type()
            disp = str(part.get("Content-Disposition") or "")
            if ctype == "text/plain" and "attachment" not in disp:
                payload = part.get_payload(decode=True)
                if payload:
                    return payload.decode(part.get_content_charset() or "utf-8", errors="replace").strip()
    else:
        payload = msg.get_payload(decode=True)
        if payload:
            return payload.decode(msg.get_content_charset() or "utf-8", errors="replace").strip()
    return ""


def _parse_subject_and_body(agent_reply: str, original_subject: str) -> tuple[str, str]:
    lines = agent_reply.strip().splitlines()
    if lines and lines[0].lower().startswith("subject:"):
        subj = lines[0].split(":", 1)[1].strip()
        body = "\n".join(lines[1:]).strip()
        return subj or f"Re: {original_subject}", body or agent_reply
    clean_orig = original_subject if original_subject.lower().startswith("re:") else f"Re: {original_subject}"
    return clean_orig, agent_reply.strip()


def _send_smtp_reply(
    support_email: str,
    app_password: str,
    to_email: str,
    subject: str,
    body: str,
    in_reply_to: str | None = None,
) -> None:
    reply_msg = EmailMessage()
    reply_msg["From"] = f"ShopCore Support <{support_email}>"
    reply_msg["To"] = to_email
    reply_msg["Subject"] = subject
    if in_reply_to:
        reply_msg["In-Reply-To"] = in_reply_to
        reply_msg["References"] = in_reply_to
    reply_msg.set_content(body)

    with smtplib.SMTP_SSL(SMTP_HOST, SMTP_PORT) as smtp:
        smtp.login(support_email, app_password)
        smtp.send_message(reply_msg)


def poll_gmail_once() -> dict:
    """Checks the dedicated ShopCore Gmail INBOX for unread customer emails, runs the agent, and replies."""
    load_dotenv(override=True)
    support_email = os.getenv("SUPPORT_EMAIL", "").strip()
    app_password = os.getenv("SUPPORT_EMAIL_APP_PASSWORD", "").strip()

    if not support_email or not app_password or support_email == "your-support-inbox@gmail.com":
        EMAIL_WORKER_STATE["configured"] = False
        EMAIL_WORKER_STATE["support_email"] = support_email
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
                if (
                    not sender_email
                    or sender_email == support_email.lower()
                    or any(sender_email.startswith(p) for p in IGNORED_SENDER_PREFIXES)
                    or msg.get("List-Unsubscribe")
                ):
                    continue

                subject = _decode_mime_words(msg.get("Subject")) or "Customer Support Request"
                body_text = _extract_plain_body(msg)
                message_id = msg.get("Message-ID")

                combined_query = f"Subject: {subject}\n\n{body_text}".strip()
                sku_match = re.search(r"\bPRD-\d{3}\b", combined_query, flags=re.IGNORECASE)
                product_id = sku_match.group(0).upper() if sku_match else None

                # Runs agent with channel='email' -> automatically saved to Developer Dashboard
                result = run_support_turn(
                    query=combined_query,
                    session_id=f"email-{sender_email}",
                    channel="email",
                    user_email=sender_email,
                    product_id=product_id,
                )

                reply_subj, reply_body = _parse_subject_and_body(result["reply"], subject)
                _send_smtp_reply(
                    support_email=support_email,
                    app_password=app_password,
                    to_email=sender_email,
                    subject=reply_subj,
                    body=reply_body,
                    in_reply_to=message_id,
                )

                processed_now += 1
                EMAIL_WORKER_STATE["processed_count"] += 1

        mail.logout()
        EMAIL_WORKER_STATE["last_error"] = None
    except Exception as exc:
        EMAIL_WORKER_STATE["last_error"] = str(exc)

    return {
        "configured": True,
        "support_email": support_email,
        "processed": processed_now,
        "last_error": EMAIL_WORKER_STATE["last_error"],
    }


async def _email_loop(interval_seconds: int = 20):
    EMAIL_WORKER_STATE["running"] = True
    while True:
        await asyncio.to_thread(poll_gmail_once)
        await asyncio.sleep(interval_seconds)


def start_email_worker_background():
    asyncio.create_task(_email_loop(20))