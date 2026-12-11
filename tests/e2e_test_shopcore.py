import time
import urllib.parse
import httpx

BASE_URL = "http://127.0.0.1:7777"
TEST_EMAIL = f"e2e.kiran.{int(time.time())}@shopcore.test"
TEST_PASSWORD = "InitialPass@123"
NEW_PASSWORD = "UpdatedPass@456"
TEST_NAME = "Sai Kiran E2E"


def assert_ok(condition: bool, label: str, detail: str = ""):
    if not condition:
        raise AssertionError(f"[FAIL] {label} -> {detail}")
    print(f"[PASS] {label}")


def run_all_tests():
    with httpx.Client(base_url=BASE_URL, timeout=60.0) as client:
        print("\n=== 1. WEBPAGE ROUTES & SEGREGATION ===")
        for path, marker in [
            ("/", "SHOPCORE"),
            ("/orders", "Your Orders"),
            ("/reset-password", "Create a new password"),
            ("/developer", "DEVELOPER OPS"),
            ("/tools", "TOOLS CATALOG"),
        ]:
            res = client.get(path)
            assert_ok(res.status_code == 200 and marker in res.text, f"GET {path} serves expected HTML")

        store_html = client.get("/").text
        assert_ok("/developer" not in store_html and "/tools" not in store_html, "Customer storefront has zero links to /developer or /tools")

        print("\n=== 2. SIGN UP, SIGN IN & FORGOT PASSWORD FLOW ===")
        res = client.post("/api/auth/signup", json={
            "name": TEST_NAME,
            "email": TEST_EMAIL,
            "password": TEST_PASSWORD,
            "tier": "Prime",
        })
        assert_ok(res.status_code == 200 and res.json()["email"] == TEST_EMAIL, "Customer account creation (POST /api/auth/signup)")

        res = client.post("/api/auth/login", json={"email": TEST_EMAIL, "password": "WrongPassword"})
        assert_ok(res.status_code == 401, "Invalid password rejected with 401")

        res = client.post("/api/auth/login", json={"email": TEST_EMAIL, "password": TEST_PASSWORD})
        assert_ok(res.status_code == 200 and res.json()["tier"] == "Prime", "Valid sign-in succeeds (POST /api/auth/login)")

        res = client.post("/api/auth/forgot-password", json={"email": TEST_EMAIL})
        assert_ok(res.status_code == 200 and "reset_link" in res.json(), "Forgot password generates reset token")
        reset_link = res.json()["reset_link"]
        token = urllib.parse.parse_qs(urllib.parse.urlparse(reset_link).query)["token"][0]

        res = client.post("/api/auth/reset-password", json={"token": token, "new_password": NEW_PASSWORD})
        assert_ok(res.status_code == 200 and res.json()["success"] is True, "Password reset updates store.db")

        res = client.post("/api/auth/login", json={"email": TEST_EMAIL, "password": NEW_PASSWORD})
        assert_ok(res.status_code == 200, "Sign-in succeeds with newly reset password")

        print("\n=== 3. CATALOG FILTERS, CART & ORDER CHECKOUT ===")
        res = client.get("/api/products")
        products = res.json()
        assert_ok(len(products) == 80, f"Catalog returns all 80 seeded products (got {len(products)})")

        res = client.get("/api/products", params={"q": "PRD-001"})
        assert_ok(len(res.json()) >= 1 and res.json()[0]["product_id"] == "PRD-001", "SKU search filters accurately")

        res = client.post("/api/orders/checkout", json={
            "user_email": TEST_EMAIL,
            "items": [
                {"product_id": "PRD-001", "quantity": 1},
                {"product_id": "PRD-002", "quantity": 1},
            ],
        })
        assert_ok(res.status_code == 200 and res.json()["placed_count"] == 2, "Checkout creates 2 Processing orders")

        res = client.get("/api/orders", params={"user_email": TEST_EMAIL})
        assert_ok(len(res.json()) == 2, "GET /api/orders returns customer's 2 orders")

        print("\n=== 4. AUTONOMOUS AI AGENT (TIER 0, BULK CANCEL, REFUND TICKET) ===")
        session_id = f"e2e-sess-{int(time.time())}"

        res = client.post("/api/support/query", json={
            "query": "Hi! Can you tell me the price and specs of PRD-001?",
            "session_id": session_id,
            "channel": "chat",
            "user_email": TEST_EMAIL,
            "product_id": "PRD-001",
        })
        r0 = res.json()
        assert_ok(res.status_code == 200 and "<thinking>" not in r0["reply"], "Tier 0 reply strips <thinking> cleanly")

        res = client.post("/api/support/query", json={
            "query": "Please cancel all of my orders",
            "session_id": session_id,
            "channel": "chat",
            "user_email": TEST_EMAIL,
        })
        r_cancel = res.json()
        assert_ok(
            res.status_code == 200 and "tool_use_failed" not in r_cancel["reply"],
            "Bulk 'cancel all of my orders' succeeds without tool schema errors",
            r_cancel["reply"],
        )

        fresh_order = client.post("/api/orders/checkout", json={
            "user_email": TEST_EMAIL,
            "items": [{"product_id": "PRD-003", "quantity": 1}],
        }).json()["order_ids"][0]

        res = client.post("/api/support/query", json={
            "query": f"I would like a refund for my order {fresh_order} because I changed my mind",
            "session_id": session_id,
            "channel": "chat",
            "user_email": TEST_EMAIL,
        })
        r_refund = res.json()
        normalized_reply = r_refund["reply"].replace("\u2011", "-").replace("\u2013", "-")
        assert_ok(
            res.status_code == 200 and "TKT-" in normalized_reply,
            "Refund request raises Ticket ID and replies warmly",
            r_refund["reply"],
        )

        print("\n=== 5. DEVELOPER OPS: ISOLATED TRACES, TICKET APPROVAL & LIVE TAKEOVER ===")
        res = client.get(f"/api/dev/conversations/{urllib.parse.quote(TEST_EMAIL)}")
        conv = res.json()
        assert_ok(len(conv["messages"]) >= 3, "Developer isolated audit trail captures all customer turns")
        assert_ok(all(m.get("thinking") for m in conv["messages"]), "Every turn stores internal <thinking> for developer")

        tickets = [t for t in client.get("/api/dev/tickets").json() if t["user_email"] == TEST_EMAIL and t["status"] == "Open"]
        assert_ok(len(tickets) >= 1, "Refund/escalation ticket appears in Developer queue")
        tid = tickets[0]["ticket_id"]

        res = client.patch(f"/api/dev/tickets/{tid}", json={
            "status": "Approved",
            "dev_notes": "Approved during E2E test",
            "customer_reply": f"Your refund ticket {tid} has been approved!",
        })
        assert_ok(res.status_code == 200 and res.json()["status"] == "Approved", "Developer approves ticket and posts update to customer")

        res = client.post("/api/dev/conversations/toggle-ai", json={"user_email": TEST_EMAIL, "paused": True})
        assert_ok(res.json()["ai_paused"] is True, "Developer pauses AI agent for this customer")

        res = client.post("/api/dev/conversations/reply", json={
            "user_email": TEST_EMAIL,
            "message": "Hi Kiran, a human specialist has taken over your chat.",
        })
        assert_ok(res.status_code == 200 and res.json()["sent"] is True, "Developer sends direct reply to customer thread")

        hist = client.get("/api/support/history", params={"user_email": TEST_EMAIL}).json()
        assert_ok(
            any("human specialist has taken over" in m["reply"] for m in hist["messages"]),
            "Customer support view receives live developer reply",
        )

        client.post("/api/dev/conversations/toggle-ai", json={"user_email": TEST_EMAIL, "paused": False})

        print("\n=== 6. TOOLS CATALOG & INTERACTIVE RUNNER ===")
        tools = client.get("/api/dev/tools").json()
        assert_ok(len(tools) == 11, f"Tools registry exposes all 11 registered tools (got {len(tools)})")
        sample = tools[0]
        assert_ok(
            all(k in sample for k in ("signature", "classes_used", "methods_performed", "source_code")),
            "Tool metadata includes signature, classes, methods, and source code",
        )

        res = client.post("/api/dev/tools/get_product_by_id/test", json={"args": {"product_id": "PRD-005"}})
        assert_ok(res.status_code == 200 and res.json().get("found") is True, "Direct tool test runner executes get_product_by_id('PRD-005')")

        print("\nALL END-TO-END CHECKS PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    run_all_tests()