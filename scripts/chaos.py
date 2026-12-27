"""Sends requests with X-Tomato-Chaos against a running gateway, for each provider in turn.

Usage: python -m scripts.chaos [base_url] [requests_per_provider]
"""
import sys
from collections import Counter

import httpx

base = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
n = int(sys.argv[2]) if len(sys.argv) > 2 else 5

key = httpx.post(f"{base}/api/eval/team", json={}).json()["api_key"]
providers = httpx.get(f"{base}/api/eval/providers").json()["providers"]
h = {"Authorization": f"Bearer {key}"}
body = {"model": "auto", "messages": [{"role": "user", "content": "Reply with OK"}]}

with httpx.Client(timeout=60) as c:
    for p in providers:
        results = Counter()
        for _ in range(n):
            for stream in (False, True):
                r = c.post(f"{base}/v1/chat/completions", headers={**h, "X-Tomato-Chaos": f"fail-provider={p}"},
                           json={**body, "stream": stream})
                results[(r.status_code, r.headers.get("x-tomato-provider"))] += 1
        ok = sum(v for (code, _), v in results.items() if code == 200)
        print(f"fail-provider={p}: {ok}/{2 * n} ok, served by {dict(results)}")
    print("breakers:", c.get(f"{base}/healthz").json()["breakers"])
