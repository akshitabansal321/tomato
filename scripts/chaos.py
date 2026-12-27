"""Sends requests with X-Tomato-Chaos against a running gateway, for each provider in turn.

Usage: python -m scripts.chaos [base_url] [requests_per_provider]
"""
import sys
from collections import Counter

import httpx

base_url = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
requests_per_provider = int(sys.argv[2]) if len(sys.argv) > 2 else 5

key = httpx.post(f"{base_url}/api/eval/team", json={}).json()["api_key"]
providers = httpx.get(f"{base_url}/api/eval/providers").json()["providers"]
headers = {"Authorization": f"Bearer {key}"}
body = {"model": "auto", "messages": [{"role": "user", "content": "Reply with OK"}]}

with httpx.Client(timeout=60) as http_client:
    for provider in providers:
        results = Counter()
        for _ in range(requests_per_provider):
            for stream in (False, True):
                response = http_client.post(f"{base_url}/v1/chat/completions",
                                            headers={**headers, "X-Tomato-Chaos": f"fail-provider={provider}"},
                                            json={**body, "stream": stream})
                results[(response.status_code, response.headers.get("x-tomato-provider"))] += 1
        successful_count = sum(count for (status_code, _), count in results.items() if status_code == 200)
        print(f"fail-provider={provider}: {successful_count}/{2 * requests_per_provider} ok, served by {dict(results)}")
    print("breakers:", http_client.get(f"{base_url}/healthz").json()["breakers"])
