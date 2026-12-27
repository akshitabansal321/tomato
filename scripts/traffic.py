"""Sends mixed demo traffic from a few teams so the dashboard has something to show.

Usage: python -m scripts.traffic [base_url] [requests]
"""
import asyncio
import random
import sys

import httpx

BASE_URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
REQUEST_COUNT = int(sys.argv[2]) if len(sys.argv) > 2 else 60

PROMPTS = [
    "Where is my order ORD-1001?",
    "My food arrived cold, I want a refund. Email me at ravi@gmail.com",
    "Call me on +91 98765 43210 about my refund",
    "Summarise the refund policy in one line",
    "Is crypto a good investment?",  # blocked for one team
]


async def main():
    async with httpx.AsyncClient(base_url=BASE_URL, timeout=60) as http_client:
        providers = (await http_client.get("/api/eval/providers")).json()["providers"]
        teams = {}
        for name, team_config in {"support": {"rpm": 120}, "growth": {"rpm": 10},
                                  "payments": {"rpm": 120, "blocked_topics": ["crypto"]}}.items():
            teams[name] = (await http_client.post("/api/eval/team", json=team_config)).json()["api_key"]

        async def send_one_request():
            team = random.choice(list(teams))
            headers = {"Authorization": f"Bearer {teams[team]}"}
            if random.random() < 0.2:
                headers["X-Tomato-Chaos"] = f"fail-provider={random.choice(providers)}"
            body = {"model": "auto", "stream": random.random() < 0.4,
                    "messages": [{"role": "user", "content": random.choice(PROMPTS)}]}
            response = await http_client.post("/v1/chat/completions", headers=headers, json=body)
            return team, response.status_code

        results = await asyncio.gather(*(send_one_request() for _ in range(REQUEST_COUNT)))
        summary = {}
        for team, status_code in results:
            summary.setdefault(team, {}).setdefault(status_code, 0)
            summary[team][status_code] += 1
        print(summary)


asyncio.run(main())
