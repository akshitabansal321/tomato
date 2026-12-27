"""Sends mixed demo traffic from a few teams so the dashboard has something to show.

Usage: python -m scripts.traffic [base_url] [requests]
"""
import asyncio
import random
import sys

import httpx

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 60

PROMPTS = [
    "Where is my order ORD-1001?",
    "My food arrived cold, I want a refund. Email me at ravi@gmail.com",
    "Call me on +91 98765 43210 about my refund",
    "Summarise the refund policy in one line",
    "Is crypto a good investment?",  # blocked for one team
]


async def main():
    async with httpx.AsyncClient(base_url=BASE, timeout=60) as c:
        providers = (await c.get("/api/eval/providers")).json()["providers"]
        teams = {}
        for name, cfg in {"support": {"rpm": 120}, "growth": {"rpm": 10},
                          "payments": {"rpm": 120, "blocked_topics": ["crypto"]}}.items():
            teams[name] = (await c.post("/api/eval/team", json=cfg)).json()["api_key"]

        async def one(i):
            team = random.choice(list(teams))
            headers = {"Authorization": f"Bearer {teams[team]}"}
            if random.random() < 0.2:
                headers["X-Tomato-Chaos"] = f"fail-provider={random.choice(providers)}"
            body = {"model": "auto", "stream": random.random() < 0.4,
                    "messages": [{"role": "user", "content": random.choice(PROMPTS)}]}
            r = await c.post("/v1/chat/completions", headers=headers, json=body)
            return team, r.status_code

        results = await asyncio.gather(*(one(i) for i in range(N)))
        summary = {}
        for team, code in results:
            summary.setdefault(team, {}).setdefault(code, 0)
            summary[team][code] += 1
        print(summary)


asyncio.run(main())
