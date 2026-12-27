"""Tomato Refund Agent — agentic loop that runs entirely through the gateway.

Tools operate on an in-memory mock orders database.
Every LLM call goes to POST /v1/chat/completions, so all traces appear on the dashboard.
Traces are grouped under X-Tomato-Session: refund-agent:<session_id>.

Usage:
    python -m scripts.refund_agent [base_url]

The script creates a fresh team + API key via the eval hook, then runs three
example refund conversations to demonstrate the full tool-call loop.
"""
import copy
import json
import sys
import time
import uuid
from datetime import datetime, timedelta, timezone

import httpx

DEFAULT_BASE_URL = "http://localhost:8000"

# ---------------------------------------------------------------------------
# Mock orders database
# ---------------------------------------------------------------------------

_ORDER_DATABASE: dict[str, dict] = {
    "ORD-001": {
        "order_id": "ORD-001",
        "customer_name": "Ravi Kumar",
        "items": ["Butter Chicken", "Naan x2", "Raita"],
        "total_amount_inr": 485.0,
        "status": "delivered",
        "ordered_at": (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat(),
        "delivered_at": (datetime.now(timezone.utc) - timedelta(hours=1, minutes=30)).isoformat(),
        "delivery_minutes": 90,  # very late
        "refund_status": None,
    },
    "ORD-002": {
        "order_id": "ORD-002",
        "customer_name": "Priya Sharma",
        "items": ["Margherita Pizza", "Garlic Bread"],
        "total_amount_inr": 320.0,
        "status": "delivered",
        "ordered_at": (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat(),
        "delivered_at": (datetime.now(timezone.utc) - timedelta(minutes=40)).isoformat(),
        "delivery_minutes": 20,
        "refund_status": None,
    },
    "ORD-003": {
        "order_id": "ORD-003",
        "customer_name": "Amit Singh",
        "items": ["Veg Biryani", "Gulab Jamun"],
        "total_amount_inr": 260.0,
        "status": "delivered",
        "ordered_at": (datetime.now(timezone.utc) - timedelta(hours=30)).isoformat(),
        "delivered_at": (datetime.now(timezone.utc) - timedelta(hours=29)).isoformat(),
        "delivery_minutes": 35,
        "refund_status": None,
    },
    "ORD-004": {
        "order_id": "ORD-004",
        "customer_name": "Sneha Patel",
        "items": ["Paneer Tikka", "Dal Makhani", "Roti x3"],
        "total_amount_inr": 540.0,
        "status": "delivered",
        "ordered_at": (datetime.now(timezone.utc) - timedelta(hours=3)).isoformat(),
        "delivered_at": (datetime.now(timezone.utc) - timedelta(hours=2, minutes=45)).isoformat(),
        "delivery_minutes": 15,
        "refund_status": "approved",  # already refunded
    },
}

_PRISTINE_ORDER_DATABASE = copy.deepcopy(_ORDER_DATABASE)
_ELIGIBLE_ORDERS: set[str] = set()  # orders that passed check_refund_eligibility in this process


def reset_database() -> None:
    _ORDER_DATABASE.clear()
    _ORDER_DATABASE.update(copy.deepcopy(_PRISTINE_ORDER_DATABASE))
    _ELIGIBLE_ORDERS.clear()


REFUND_POLICY = {
    "eligible_reasons": [
        "food arrived cold",
        "wrong items delivered",
        "items missing from order",
        "food damaged or spilled",
        "delivery more than 45 minutes late",
    ],
    "ineligible_reasons": [
        "change of mind",
        "complaint raised after 24 hours",
        "order already refunded",
    ],
    "max_complaint_window_hours": 24,
    "late_delivery_threshold_minutes": 45,
}


# ---------------------------------------------------------------------------
# Tool implementations (run locally, not through the LLM)
# ---------------------------------------------------------------------------

# Phrases that map a free-text complaint to a policy reason. The model decides what the customer
# said; the tools decide what the policy allows, so a weak model cannot talk its way into a refund.
ELIGIBLE_REASON_KEYWORDS = {
    "food arrived cold": ("cold", "not hot", "lukewarm"),
    "wrong items delivered": ("wrong", "different item", "instead of", "not what i ordered"),
    "items missing from order": ("missing", "not included", "left out", "forgot"),
    "food damaged or spilled": ("damaged", "spilled", "spill", "leak", "crushed", "stale", "rotten"),
    "delivery more than 45 minutes late": ("late", "delay", "took too long"),
}
INELIGIBLE_REASON_KEYWORDS = ("changed my mind", "change of mind", "don't want", "do not want", "no longer want",
                              "ordered by mistake", "cancel")


def classify_reason(complaint_reason: str, delivery_minutes: int) -> str | None:
    """Returns the matching policy reason, or None if the complaint isn't covered."""
    text = complaint_reason.lower()
    matched = [reason for reason, keywords in ELIGIBLE_REASON_KEYWORDS.items()
               if any(keyword in text for keyword in keywords)]
    if "delivery more than 45 minutes late" in matched and delivery_minutes <= REFUND_POLICY["late_delivery_threshold_minutes"]:
        matched.remove("delivery more than 45 minutes late")  # said "late", but the order was on time
    if matched:
        return matched[0]
    return None

def tool_get_order(order_id: str) -> dict:
    order = _ORDER_DATABASE.get(order_id)
    if order is None:
        return {"error": f"Order '{order_id}' not found in the database."}
    return {key: value for key, value in order.items() if key != "refund_status"}


def tool_check_refund_eligibility(order_id: str, complaint_reason: str) -> dict:
    order = _ORDER_DATABASE.get(order_id)
    if order is None:
        return {"eligible": False, "reason": f"Order '{order_id}' not found."}

    if order.get("refund_status") == "approved":
        return {"eligible": False, "reason": "A refund has already been issued for this order."}

    ordered_at = datetime.fromisoformat(order["ordered_at"])
    hours_since_order = (datetime.now(timezone.utc) - ordered_at).total_seconds() / 3600
    if hours_since_order > REFUND_POLICY["max_complaint_window_hours"]:
        return {
            "eligible": False,
            "reason": f"Complaint window has passed. Order was placed {hours_since_order:.1f} hours ago "
                      f"(limit: {REFUND_POLICY['max_complaint_window_hours']} hours).",
        }

    delivery_minutes = order.get("delivery_minutes", 0)
    late_delivery = delivery_minutes > REFUND_POLICY["late_delivery_threshold_minutes"]
    policy_reason = classify_reason(complaint_reason, delivery_minutes)
    if policy_reason is None:
        explanation = ("The customer only changed their mind, which the refund policy does not cover."
                       if any(phrase in complaint_reason.lower() for phrase in INELIGIBLE_REASON_KEYWORDS)
                       else "The complaint does not match any refund reason in the policy.")
        return {"eligible": False, "reason": explanation, "delivery_minutes": delivery_minutes,
                "policy_summary": REFUND_POLICY["eligible_reasons"]}

    _ELIGIBLE_ORDERS.add(order_id)
    return {
        "eligible": True,
        "order_id": order_id,
        "amount_inr": order["total_amount_inr"],
        "policy_reason": policy_reason,
        "complaint_reason": complaint_reason,
        "delivery_was_late": late_delivery,
        "delivery_minutes": delivery_minutes,
    }


def tool_process_refund(order_id: str, amount_inr: float, reason: str) -> dict:
    order = _ORDER_DATABASE.get(order_id)
    if order is None:
        return {"success": False, "error": f"Order '{order_id}' not found."}

    if order.get("refund_status") == "approved":
        return {"success": False, "error": "Refund already processed for this order."}

    if order_id not in _ELIGIBLE_ORDERS:
        return {"success": False,
                "error": "Refund blocked: check_refund_eligibility has not confirmed this order is eligible."}

    if amount_inr <= 0 or amount_inr > order["total_amount_inr"]:
        return {
            "success": False,
            "error": f"Invalid refund amount ₹{amount_inr}. "
                     f"Order total is ₹{order['total_amount_inr']}.",
        }

    # Mutate the in-memory database to reflect the refund
    _ORDER_DATABASE[order_id]["refund_status"] = "approved"

    refund_transaction_id = "REF-" + uuid.uuid4().hex[:8].upper()
    return {
        "success": True,
        "refund_transaction_id": refund_transaction_id,
        "order_id": order_id,
        "refunded_amount_inr": amount_inr,
        "reason": reason,
        "message": f"Refund of ₹{amount_inr} initiated successfully. "
                   f"Transaction ID: {refund_transaction_id}. "
                   f"Amount will be credited within 3-5 business days.",
    }


# ---------------------------------------------------------------------------
# Tool registry: maps tool name -> callable
# ---------------------------------------------------------------------------

TOOL_REGISTRY = {
    "get_order": tool_get_order,
    "check_refund_eligibility": tool_check_refund_eligibility,
    "process_refund": tool_process_refund,
}

TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "get_order",
            "description": "Fetch order details from the database by order ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "The order ID, e.g. ORD-001"},
                },
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_refund_eligibility",
            "description": (
                "Check whether an order is eligible for a refund given the customer's complaint. "
                "Always call this before process_refund."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                    "complaint_reason": {
                        "type": "string",
                        "description": "Short description of why the customer wants a refund.",
                    },
                },
                "required": ["order_id", "complaint_reason"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "process_refund",
            "description": (
                "Issue a refund for an eligible order. "
                "Only call this after check_refund_eligibility confirms eligibility."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                    "amount_inr": {
                        "type": "number",
                        "description": "Refund amount in INR. Must not exceed the order total.",
                    },
                    "reason": {"type": "string", "description": "Reason for the refund."},
                },
                "required": ["order_id", "amount_inr", "reason"],
            },
        },
    },
]

SYSTEM_PROMPT = """You are the Tomato Refund Agent, a helpful assistant for Tomato food delivery.

Your job is to handle customer refund requests by:
1. Looking up the order details using get_order.
2. Checking eligibility using check_refund_eligibility.
3. If eligible, processing the refund using process_refund.
4. Explaining the outcome clearly to the customer.

Refund policy:
- Approve: food arrived cold, wrong items, missing items, damaged food, delivery > 45 minutes late.
- Deny: change of mind, complaint after 24 hours, order already refunded.

Always be polite and empathetic. If denying, explain why clearly."""


# ---------------------------------------------------------------------------
# Agentic loop
# ---------------------------------------------------------------------------

def execute_tool_call(tool_call: dict) -> str:
    function_name = tool_call["function"]["name"]
    try:
        arguments = json.loads(tool_call["function"]["arguments"])
    except (ValueError, KeyError):
        return json.dumps({"error": "Invalid tool call arguments."})

    tool_function = TOOL_REGISTRY.get(function_name)
    if tool_function is None:
        return json.dumps({"error": f"Unknown tool: {function_name}"})

    result = tool_function(**arguments)
    return json.dumps(result, ensure_ascii=False)


def post_with_rate_limit_retries(http_client: httpx.Client, headers: dict, request_body: dict,
                                 max_retries: int = 4) -> httpx.Response:
    """Waits out 429s using the gateway's Retry-After. Any other error is raised with its message."""
    for attempt_number in range(max_retries + 1):
        response = http_client.post("/v1/chat/completions", headers=headers, json=request_body)
        if response.status_code == 429 and attempt_number < max_retries:
            time.sleep(min(60.0, float(response.headers.get("retry-after", "5"))))
            continue
        if response.status_code != 200:
            raise RuntimeError(f"gateway returned {response.status_code}: {response.text[:300]}")
        return response
    raise RuntimeError("unreachable")


def run_refund_conversation(
    http_client: httpx.Client,
    api_key: str,
    session_id: str,
    customer_message: str,
) -> str:
    """Runs one full refund conversation. Returns the agent's final reply."""
    headers = {
        "Authorization": f"Bearer {api_key}",
        "X-Tomato-Session": f"refund-agent:{session_id}",
    }
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": customer_message},
    ]

    max_tool_rounds = 6  # prevent infinite loops
    for round_number in range(max_tool_rounds):
        response = post_with_rate_limit_retries(http_client, headers, {
            "model": "auto",
            "messages": messages,
            "tools": TOOL_DEFINITIONS,
            "tool_choice": "auto",
            "temperature": 0.2,
            "max_tokens": 1024,
        })
        completion = response.json()

        assistant_message = completion["choices"][0]["message"]
        finish_reason = completion["choices"][0]["finish_reason"]
        messages.append(assistant_message)

        if finish_reason != "tool_calls" or not assistant_message.get("tool_calls"):
            # Agent is done — return the final text reply
            return assistant_message.get("content") or "(no reply)"

        # Execute every tool the agent requested, then feed results back
        for tool_call in assistant_message["tool_calls"]:
            tool_result_text = execute_tool_call(tool_call)
            print(f"    [tool] {tool_call['function']['name']}({tool_call['function']['arguments'][:80]})")
            print(f"           -> {tool_result_text[:120]}")
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call["id"],
                "content": tool_result_text,
            })

    return "(agent exceeded maximum tool rounds)"


# ---------------------------------------------------------------------------
# Demo conversations
# ---------------------------------------------------------------------------

DEMO_CONVERSATIONS = [
    ("ORD-001", "Hi, my order ORD-001 arrived really late and the food was cold. I'd like a refund."),
    ("ORD-002", "I want to cancel my order ORD-002 and get a refund. I just changed my mind."),
    ("ORD-003", "My order ORD-003 was placed yesterday and the biryani was completely wrong. Can I get a refund?"),
]


def main():
    base_url = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_BASE_URL
    print(f"Tomato Refund Agent — connecting to {base_url}\n")

    with httpx.Client(base_url=base_url, timeout=120) as http_client:
        # Create a fresh team with a generous RPM for the demo
        api_key = http_client.post("/api/eval/team", json={"rpm": 120}).json()["api_key"]
        print(f"API key: {api_key[:14]}...\n")

        for order_id, customer_message in DEMO_CONVERSATIONS:
            session_id = uuid.uuid4().hex[:12]
            print(f"{'=' * 70}")
            print(f"Session: refund-agent:{session_id}  |  Order: {order_id}")
            print(f"Customer: {customer_message}")
            print()

            agent_reply = run_refund_conversation(http_client, api_key, session_id, customer_message)

            print(f"\nAgent: {agent_reply}")
            print()

        print(f"{'=' * 70}")
        print(f"Done. View traces at {base_url}/dashboard")
        print(f"Filter by session prefix 'refund-agent:' in GET /api/traces?session=refund-agent:<id>")


if __name__ == "__main__":
    main()
