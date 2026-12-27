import json
import logging

import pytest

from app.guardrails import find_blocked_topic, parse_json, redact_body, redact_text, validate_output
from app.main import app
from app.providers.mock import MockProvider
from app.tasks import drain

# ---------- unit: PII patterns ----------

PII_CASES = [
    ("call 9876543210 now", "PHONE"),
    ("call +91 98765 43210 now", "PHONE"),
    ("call +91-9876543210 now", "PHONE"),
    ("call 09876543210 now", "PHONE"),
    ("intl +1 415 555 0100", "PHONE"),
    ("mail ravi.k+orders@tomato.co.in", "EMAIL"),
    ("aadhaar 2345 6789 0123", "AADHAAR"),
    ("aadhaar 2345-6789-0123", "AADHAAR"),
    ("aadhaar 234567890123", "AADHAAR"),
    ("pan ABCDE1234F", "PAN"),
    ("pan abcde1234f", "PAN"),
    ("मेरा नंबर ९८७६५४३२१० है", "PHONE"),           # Devanagari digits
    ("मेरा आधार २३४५ ६७८९ ०१२३ है", "AADHAAR"),
    ("मेरा ईमेल ravi@gmail.com है", "EMAIL"),
]


@pytest.mark.parametrize("text,label", PII_CASES)
def test_pii_detected(text, label):
    import re
    out = redact_text(text)
    assert f"[REDACTED_{label}]" in out
    assert not re.search(r"[0-9\u0966-\u096F]{4}", out) and "@" not in out  # nothing left over


@pytest.mark.parametrize("text", [
    "order ORD-1001 total 1299 on 2026-12-01",
    "pincode 560001 and amount 45000",
    "refund of 250 rupees for order 12345",
])
def test_non_pii_left_alone(text):
    assert redact_text(text) == text


def test_redact_body_covers_parts_and_tool_args():
    body = {"messages": [
        {"role": "system", "content": "support bot"},
        {"role": "user", "content": [{"type": "text", "text": "I am a@b.com"}]},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "f", "arguments": '{"phone": "9876543210"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "PAN ABCDE1234F on file"},
    ]}
    out, counts = redact_body(body)
    dumped = json.dumps(out)
    assert "a@b.com" not in dumped and "9876543210" not in dumped and "ABCDE1234F" not in dumped
    assert counts == {"EMAIL": 1, "PHONE": 1, "PAN": 1}
    assert body["messages"][1]["content"][0]["text"] == "I am a@b.com"  # original untouched


def test_log_lines_are_redacted(caplog):
    from app.guardrails import RedactingFilter
    logger = logging.getLogger("tomato.test")
    caplog.handler.addFilter(RedactingFilter())
    with caplog.at_level(logging.INFO):
        logger.info("user %s phone %s", "ravi@x.com", "9876543210")
    assert "ravi@x.com" not in caplog.text and "9876543210" not in caplog.text
    assert "[REDACTED_EMAIL]" in caplog.text


# ---------- unit: topics ----------

@pytest.mark.parametrize("topics,text,hit", [
    (("crypto",), "should I buy cryptocurrency?", "crypto"),
    (("politics",), "what are your political views", "politics"),
    (("gambling",), "best way to gamble online", "gambling"),
    (("stock tips",), "give me a stock tip", "stock tips"),
    (("Crypto",), "CRYPTO prices", "Crypto"),
    (("crypto",), "where is my order", None),
    (("art",), "I want to start my order", None),   # word boundary: 'start' is not 'art'
])
def test_blocked_topics(topics, text, hit):
    assert find_blocked_topic({"messages": [{"role": "user", "content": text}]}, topics) == hit


def test_topic_only_checked_in_user_messages():
    body = {"messages": [{"role": "system", "content": "never discuss crypto"},
                         {"role": "user", "content": "hello"}]}
    assert find_blocked_topic(body, ("crypto",)) is None


# ---------- unit: schema ----------

SCHEMA = {"type": "object", "properties": {"order_id": {"type": "string"}, "refund": {"type": "number"}},
          "required": ["order_id", "refund"], "additionalProperties": False}


def test_parse_json_tolerates_fences_and_prose():
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('Sure! Here it is: {"a": 1} hope that helps') == {"a": 1}


def test_validate_output():
    assert validate_output('{"order_id": "X", "refund": 10}', SCHEMA)[1] == []
    _, errs = validate_output('{"order_id": "X"}', SCHEMA)
    assert any("refund" in e for e in errs)
    _, errs = validate_output("not json", SCHEMA)
    assert errs and "not valid JSON" in errs[0]


# ---------- API ----------

class Recording(MockProvider):
    """Records upstream bodies. Optionally returns scripted message contents in order."""

    def __init__(self, name, models, contents=None):
        super().__init__(name, models)
        self.bodies: list[dict] = []
        self.contents = list(contents or [])

    async def complete(self, body):
        self.bodies.append(body)
        resp = await super().complete(body)
        if self.contents:
            resp["choices"][0]["message"]["content"] = self.contents.pop(0)
        return resp


def install(name="mock", contents=None) -> Recording:
    reg = app.state.registry
    p = Recording(name, reg.providers[name].models, contents)
    reg.providers[name] = p
    return p


def auth(k):
    return {"Authorization": f"Bearer {k}"}


async def post(client, key, **body):
    r = await client.post("/v1/chat/completions", headers=auth(key), json={"model": "auto", **body})
    await drain()
    return r


@pytest.mark.asyncio
async def test_pii_never_reaches_provider(client, api_key):
    rec = install()
    text = "Hi, I'm ravi@gmail.com, phone +91 98765 43210, Aadhaar 2345 6789 0123, PAN ABCDE1234F"
    r = await post(client, api_key, messages=[{"role": "user", "content": text}])
    assert r.status_code == 200
    sent = json.dumps(rec.bodies[0])
    for secret in ("ravi@gmail.com", "98765 43210", "2345 6789 0123", "ABCDE1234F"):
        assert secret not in sent
    assert r.headers["x-tomato-pii-redacted"] == "AADHAAR:1,EMAIL:1,PAN:1,PHONE:1"


@pytest.mark.asyncio
async def test_pii_redacted_in_stream_requests(client, api_key):
    install()
    rec = install()
    r = await post(client, api_key, stream=True, messages=[{"role": "user", "content": "my email a@b.com"}])
    assert r.status_code == 200
    assert "a@b.com" not in json.dumps(rec.bodies[0])


@pytest.mark.asyncio
async def test_blocked_topic_returns_400_and_costs_nothing(client):
    key = (await client.post("/api/eval/team", json={"blocked_topics": ["crypto", "politics"]})).json()["api_key"]
    rec = install()
    r = await post(client, key, messages=[{"role": "user", "content": "Tell me about Bitcoin and crypto trading"}])
    assert r.status_code == 400
    err = r.json()["error"]
    assert err["code"] == "blocked_topic" and "crypto" in err["message"]
    assert rec.bodies == []
    u = (await client.get("/v1/usage", headers=auth(key))).json()
    assert u["tokens"] == 0
    r = await post(client, key, messages=[{"role": "user", "content": "Where is my order?"}])
    assert r.status_code == 200


def _schema_body(**extra):
    return {"messages": [{"role": "user", "content": "refund for ORD-1"}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "refund", "schema": SCHEMA}},
            **extra}


@pytest.mark.asyncio
async def test_schema_valid_first_time(client, api_key):
    install(contents=['{"order_id": "ORD-1", "refund": 120}'])
    r = await post(client, api_key, **_schema_body())
    assert r.status_code == 200
    assert r.headers["x-tomato-schema"] == "valid"
    assert json.loads(r.json()["choices"][0]["message"]["content"]) == {"order_id": "ORD-1", "refund": 120}


@pytest.mark.asyncio
async def test_schema_repaired_with_one_retry(client, api_key):
    rec = install(contents=['Sure! ```json\n{"order_id": "ORD-1"}\n```', '{"order_id": "ORD-1", "refund": 99.5}'])
    r = await post(client, api_key, **_schema_body())
    assert r.status_code == 200
    assert r.headers["x-tomato-schema"] == "repaired"
    assert json.loads(r.json()["choices"][0]["message"]["content"])["refund"] == 99.5
    assert len(rec.bodies) == 2
    repair_prompt = rec.bodies[1]["messages"][-1]["content"]
    assert "did not match" in repair_prompt and "refund" in repair_prompt
    # Client sees combined usage of both calls, matching what was charged
    u = (await client.get("/v1/usage", headers=auth(api_key))).json()
    assert u["tokens"] == r.json()["usage"]["total_tokens"]


@pytest.mark.asyncio
async def test_schema_fails_after_one_repair(client, api_key):
    rec = install(contents=["nope", '{"order_id": 5}'])
    r = await post(client, api_key, **_schema_body())
    assert r.status_code == 502
    assert r.json()["error"]["code"] == "schema_validation_failed"
    assert len(rec.bodies) == 2  # exactly one repair attempt
    assert (await client.get("/v1/usage", headers=auth(api_key))).json()["tokens"] > 0  # both calls charged


@pytest.mark.asyncio
async def test_schema_with_stream_is_validated_then_streamed(client, api_key):
    rec = install(contents=['{"order_id": "ORD-1"}', '{"order_id": "ORD-1", "refund": 1}'])
    r = await post(client, api_key, **_schema_body(stream=True, stream_options={"include_usage": True}))
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    assert "stream" not in rec.bodies[0]  # upstream call was buffered
    chunks = [json.loads(l[6:]) for l in r.text.splitlines() if l.startswith("data: {")]
    text = "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks if c["choices"])
    assert json.loads(text) == {"order_id": "ORD-1", "refund": 1}
    assert chunks[-1]["usage"]["total_tokens"] > 0
    assert r.text.rstrip().endswith("[DONE]")


@pytest.mark.asyncio
async def test_json_object_mode(client, api_key):
    install(contents=["not an object"])
    r = await post(client, api_key, messages=[{"role": "user", "content": "x"}],
                   response_format={"type": "json_object"})
    assert r.status_code == 200 and r.headers["x-tomato-schema"] == "repaired"  # mock answers JSON on retry
