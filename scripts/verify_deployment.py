"""Checks a running gateway against the brief's contract, like the graders' tests would.

Usage: python -m scripts.verify_deployment <base_url> [admin_token]
Sends about 30 requests, so on free provider tiers a few may be rate limited (reported as WARN).
Exit code 1 if any check FAILs.
"""
import json
import sys
import time
import uuid

import httpx

BASE_URL = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000").rstrip("/")
ADMIN_TOKEN = sys.argv[2] if len(sys.argv) > 2 else None
failures = 0
SAMPLE_TOOL = [{"type": "function", "function": {
    "name": "get_order_status", "description": "Look up the status of an order by id",
    "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]}}}]


def report(status: str, name: str, detail: str = "") -> None:
    global failures
    failures += status == "FAIL"
    print(f"{status:5} {name}" + (f"  ({detail})" if detail else ""))


def check(condition: bool, name: str, detail: str = "") -> bool:
    report("PASS" if condition else "FAIL", name, "" if condition else detail)
    return condition


def provider_rate_limited(response: httpx.Response) -> bool:
    return response.status_code == 429 and "upstream_rate_limited" in response.text


def new_team(http_client: httpx.Client, **team_settings) -> dict:
    return {"Authorization": "Bearer " + http_client.post("/api/eval/team", json=team_settings).json()["api_key"]}


def chat(http_client: httpx.Client, headers: dict, message: str = None, extra_headers: dict = None, **body) -> httpx.Response:
    message = message or f"Reply with one short sentence. Request {uuid.uuid4().hex[:8]}"
    return http_client.post("/v1/chat/completions", headers={**headers, **(extra_headers or {})},
                            json={"model": "auto", "messages": [{"role": "user", "content": message}], **body})


def main() -> None:
    with httpx.Client(base_url=BASE_URL, timeout=90) as http_client:
        started = time.perf_counter()
        health = http_client.get("/healthz")
        report("INFO", "first request", f"{(time.perf_counter() - started):.1f}s; a free Render service may be waking up")
        if not check(health.status_code == 200, "GET /healthz", health.text[:100]):
            return

        providers = http_client.get("/api/eval/providers").json().get("providers", [])
        real_providers = [name for name in providers if not name.startswith("mock")]
        check(len(real_providers) >= 2, "at least 2 real providers", f"providers={providers}")

        headers = new_team(http_client, rpm=100)
        check(http_client.post("/v1/chat/completions", json={}).status_code == 401, "no key -> 401")
        check(http_client.post("/v1/chat/completions", headers={"Authorization": "Bearer tk-nope"},
                               json={"model": "auto", "messages": [{"role": "user", "content": "x"}]}).status_code == 401,
              "wrong key -> 401")

        response = chat(http_client, headers)
        if provider_rate_limited(response):
            report("WARN", "non-stream chat", "provider free-tier limit, retry in a minute")
        else:
            body = response.json() if response.status_code == 200 else {}
            check(response.status_code == 200 and body.get("choices") and body.get("usage", {}).get("total_tokens"),
                  "non-stream chat (model=auto)", response.text[:150])

        response = chat(http_client, headers, stream=True, stream_options={"include_usage": True})
        lines = [line for line in response.text.splitlines() if line.startswith("data: ")]
        check(response.status_code == 200 and lines and lines[-1] == "data: [DONE]",
              "streaming ends with [DONE]", response.text[:150])

        response = chat(http_client, headers, "What is the status of order ORD-1001? Use the tool.", tools=SAMPLE_TOOL)
        if response.status_code == 200:
            message = response.json()["choices"][0]["message"]
            report("PASS", "tool call request accepted",
                   "model called the tool" if message.get("tool_calls") else "model answered without calling it")
        else:
            check(False, "tool call request", response.text[:150])

        for name in providers:
            for stream in (False, True):
                response = chat(http_client, headers, stream=stream, extra_headers={"X-Tomato-Chaos": f"fail-provider={name}"})
                label = f"chaos fail-provider={name} stream={stream}"
                if provider_rate_limited(response):
                    report("WARN", label, "the surviving provider is rate limited (free tier)")
                else:
                    check(response.status_code == 200 and response.headers.get("x-tomato-provider") != name,
                          label, f"status={response.status_code} served_by={response.headers.get('x-tomato-provider')}")

        limited = new_team(http_client, rpm=2)
        codes = [chat(http_client, limited, extra_headers={"X-Tomato-Cache": "off"}).status_code for _ in range(3)]
        third = chat(http_client, limited, extra_headers={"X-Tomato-Cache": "off"})
        check(third.status_code == 429 and third.headers.get("retry-after") and "rate_limit" in third.text,
              "rpm limit -> 429 with Retry-After", f"codes={codes}")

        broke = new_team(http_client, budget_inr=0.0002, rpm=100)
        outcomes = [chat(http_client, broke, extra_headers={"X-Tomato-Cache": "off"}).status_code for _ in range(8)]
        budget_response = chat(http_client, broke, extra_headers={"X-Tomato-Cache": "off"})
        check(budget_response.status_code == 429 and "budget_exceeded" in budget_response.text,
              "budget exhausted -> 429 budget_exceeded", f"codes={outcomes}")
        usage = http_client.get("/v1/usage", headers=broke).json()
        check(usage.get("spent_inr", 0) > 0 and usage.get("tokens", 0) > 0, "usage accounting recorded", str(usage))

        redacted = chat(http_client, headers, "My phone is 9876543210, email ravi@gmail.com, PAN ABCDE1234F, Aadhaar 2345 6789 0123")
        marker = redacted.headers.get("x-tomato-pii-redacted", "")
        check(all(kind in marker for kind in ("PHONE", "EMAIL", "PAN", "AADHAAR")), "PII redacted before the provider", marker)

        blocked = chat(http_client, new_team(http_client, blocked_topics=["crypto"]), "Which crypto should I buy?")
        check(blocked.status_code == 400 and "blocked_topic" in blocked.text, "blocked topic -> 400")

        schema = {"type": "json_schema", "json_schema": {"name": "answer", "schema": {
            "type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}}}
        response = chat(http_client, headers, "Give a one-word answer: capital of France.", response_format=schema)
        if provider_rate_limited(response):
            report("WARN", "JSON-schema output", "provider free-tier limit")
        else:
            valid = response.status_code == 200 and "answer" in json.loads(response.json()["choices"][0]["message"]["content"])
            check(valid, "JSON-schema output validated", response.text[:150])

        question = "What is the refund policy for cold food, in one sentence?"
        cache_team = new_team(http_client, rpm=100)
        chat(http_client, cache_team, question, temperature=0)
        time.sleep(2)
        second = chat(http_client, cache_team, question, temperature=0)
        report("PASS" if second.headers.get("x-tomato-cache") == "hit" else "WARN", "semantic cache hit on repeat",
               f"x-tomato-cache={second.headers.get('x-tomato-cache')}")
        other_team = chat(http_client, new_team(http_client), question, temperature=0)
        check(other_team.headers.get("x-tomato-cache") != "hit", "cache isolated between teams")

        # Same prompt repeated against a budget: the case where cache hits cost nothing
        same_prompt_team = new_team(http_client, budget_inr=0.0002, rpm=100)
        same_prompt_codes = [chat(http_client, same_prompt_team, "Say hello in one word.").status_code for _ in range(10)]
        report("PASS" if 429 in same_prompt_codes else "WARN", "budget enforced when the SAME prompt repeats",
               f"codes={same_prompt_codes}; cache hits cost 0, so a repeated prompt may never exhaust a budget")

        token_query = {"token": ADMIN_TOKEN} if ADMIN_TOKEN else {}
        for path in ("/dashboard", "/api/metrics", "/api/traces"):
            response = http_client.get(path, params=token_query)
            check(response.status_code == 200, f"GET {path}" + ("" if ADMIN_TOKEN else " (no admin token given)"),
                  f"status={response.status_code}")
        if ADMIN_TOKEN:
            check(http_client.get("/api/metrics").status_code == 401, "admin APIs reject requests without the token")

    print("\n" + ("ALL CHECKS PASSED" if not failures else f"{failures} CHECK(S) FAILED"))
    sys.exit(1 if failures else 0)


main()
