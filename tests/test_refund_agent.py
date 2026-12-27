import json

import httpx
import pytest

from scripts import refund_agent as agent


@pytest.fixture(autouse=True)
def fresh_database():
    agent.reset_database()
    yield
    agent.reset_database()


def refund(order_id, reason, amount=None):
    """Runs the same two steps the agent runs, in order."""
    eligibility = agent.tool_check_refund_eligibility(order_id, reason)
    if not eligibility["eligible"]:
        return eligibility, None
    return eligibility, agent.tool_process_refund(order_id, amount or eligibility["amount_inr"], reason)


# ---------- policy is enforced by the tools ----------

def test_cold_food_is_refunded_and_database_is_updated():
    eligibility, outcome = refund("ORD-001", "the food arrived cold")
    assert eligibility["eligible"] and eligibility["policy_reason"] == "food arrived cold"
    assert outcome["success"] and outcome["refunded_amount_inr"] == 485.0
    assert outcome["refund_transaction_id"].startswith("REF-")
    assert agent._ORDER_DATABASE["ORD-001"]["refund_status"] == "approved"


def test_change_of_mind_is_not_eligible_whatever_the_model_says():
    eligibility, outcome = refund("ORD-002", "I just changed my mind")
    assert eligibility["eligible"] is False and "changed their mind" in eligibility["reason"]
    assert outcome is None
    # Even if the model ignores the tool result and calls process_refund anyway:
    forced = agent.tool_process_refund("ORD-002", 320.0, "changed my mind")
    assert forced["success"] is False and "not confirmed" in forced["error"]
    assert agent._ORDER_DATABASE["ORD-002"]["refund_status"] is None


def test_late_complaint_on_an_on_time_order_is_not_eligible():
    eligibility = agent.tool_check_refund_eligibility("ORD-002", "my order was very late")  # 20 min delivery
    assert eligibility["eligible"] is False


def test_genuinely_late_delivery_is_eligible():
    eligibility = agent.tool_check_refund_eligibility("ORD-001", "it took too long to arrive")  # 90 min
    assert eligibility["eligible"] and eligibility["delivery_was_late"]


def test_complaint_window_is_enforced():
    eligibility = agent.tool_check_refund_eligibility("ORD-003", "the biryani was wrong")  # placed 30 h ago
    assert eligibility["eligible"] is False and "window" in eligibility["reason"]


def test_double_refund_is_blocked():
    refund("ORD-001", "arrived cold")
    assert agent.tool_check_refund_eligibility("ORD-001", "arrived cold")["eligible"] is False
    assert agent.tool_process_refund("ORD-001", 485.0, "again")["success"] is False
    already_refunded = agent.tool_check_refund_eligibility("ORD-004", "food was cold")
    assert already_refunded["eligible"] is False and "already" in already_refunded["reason"]


def test_refund_amount_is_validated_and_needs_eligibility_first():
    assert agent.tool_process_refund("ORD-001", 485.0, "x")["success"] is False  # no eligibility check yet
    agent.tool_check_refund_eligibility("ORD-001", "arrived cold")
    assert agent.tool_process_refund("ORD-001", 9999.0, "x")["success"] is False
    assert agent.tool_process_refund("ORD-001", -5.0, "x")["success"] is False
    assert agent.tool_process_refund("ORD-001", 100.0, "partial")["success"] is True


def test_unknown_order_and_unknown_tool():
    assert "not found" in agent.tool_get_order("ORD-999")["error"]
    assert agent.tool_check_refund_eligibility("ORD-999", "cold")["eligible"] is False
    assert "Unknown tool" in json.loads(agent.execute_tool_call(
        {"function": {"name": "drop_database", "arguments": "{}"}}))["error"]
    assert "Invalid" in json.loads(agent.execute_tool_call(
        {"function": {"name": "get_order", "arguments": "not json"}}))["error"]


def test_get_order_hides_internal_refund_status():
    assert "refund_status" not in agent.tool_get_order("ORD-001")


# ---------- the loop, against a scripted gateway ----------

def tool_call_reply(call_id, name, arguments):
    return {"choices": [{"finish_reason": "tool_calls", "message": {
        "role": "assistant", "content": None,
        "tool_calls": [{"id": call_id, "type": "function",
                        "function": {"name": name, "arguments": json.dumps(arguments)}}]}}]}


def text_reply(text):
    return {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": text}}]}


def scripted_gateway(replies, seen_requests):
    queue = list(replies)

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append(request)
        reply = queue.pop(0)
        if isinstance(reply, httpx.Response):
            return reply
        return httpx.Response(200, json=reply)
    return httpx.Client(base_url="http://gateway", transport=httpx.MockTransport(handler))


def test_loop_runs_tools_and_sends_results_back_through_the_gateway():
    seen_requests = []
    replies = [
        tool_call_reply("c1", "get_order", {"order_id": "ORD-001"}),
        tool_call_reply("c2", "check_refund_eligibility", {"order_id": "ORD-001", "complaint_reason": "arrived cold"}),
        tool_call_reply("c3", "process_refund", {"order_id": "ORD-001", "amount_inr": 485, "reason": "cold"}),
        text_reply("Refund of ₹485 issued."),
    ]
    with scripted_gateway(replies, seen_requests) as gateway_client:
        final_text = agent.run_refund_conversation(gateway_client, "tk-test", "session-1", "cold food, ORD-001")
    assert final_text == "Refund of ₹485 issued."
    assert agent._ORDER_DATABASE["ORD-001"]["refund_status"] == "approved"
    assert len(seen_requests) == 4
    assert all(request.url.path == "/v1/chat/completions" for request in seen_requests)  # only the gateway
    assert all(request.headers["x-tomato-session"] == "refund-agent:session-1" for request in seen_requests)
    last_messages = json.loads(seen_requests[-1].content)["messages"]
    assert [message["role"] for message in last_messages] == ["system", "user", "assistant", "tool",
                                                              "assistant", "tool", "assistant", "tool"]
    assert json.loads(last_messages[-1]["content"])["success"] is True


def test_loop_stops_after_max_rounds():
    replies = [tool_call_reply(f"c{n}", "get_order", {"order_id": "ORD-001"}) for n in range(10)]
    with scripted_gateway(replies, []) as gateway_client:
        final_text = agent.run_refund_conversation(gateway_client, "tk-test", "s", "hi")
    assert "exceeded" in final_text


def test_rate_limit_is_waited_out_and_other_errors_are_clear(monkeypatch):
    sleeps = []
    monkeypatch.setattr(agent.time, "sleep", sleeps.append)
    rate_limited = httpx.Response(429, headers={"retry-after": "7"}, json={"error": {"message": "slow"}})
    with scripted_gateway([rate_limited, text_reply("ok")], []) as gateway_client:
        assert agent.run_refund_conversation(gateway_client, "tk-test", "s", "hi") == "ok"
    assert sleeps == [7.0]
    server_error = httpx.Response(503, json={"error": {"message": "all providers failed"}})
    with scripted_gateway([server_error], []) as gateway_client:
        with pytest.raises(RuntimeError, match="503"):
            agent.run_refund_conversation(gateway_client, "tk-test", "s", "hi")
