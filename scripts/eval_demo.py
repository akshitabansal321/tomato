"""End-to-end prompt registry demo: two versions, a dataset, an eval run, then promotion of the winner.

Usage: python -m scripts.eval_demo [base_url] [model_a model_b]
With no models given it uses the first two from GET /v1/models.
"""
import sys
import time

import httpx

BASE_URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
REQUESTED_MODELS = sys.argv[2:4]

SYSTEM_V1 = "You triage Tomato food-delivery refund requests. Reply with one word: approve or deny."
SYSTEM_V2 = ("You triage Tomato food-delivery refund requests. Policy: approve when food arrived cold, "
             "damaged, wrong or missing, or the order was over 45 minutes late. Deny change-of-mind requests "
             "and complaints after 24 hours. Reply with exactly one lowercase word: approve or deny.")
USER_TEMPLATE = "Order {{order_id}}. Customer says: {{complaint}}"
CASES = [
    ("ORD-101", "The biryani arrived completely cold.", "approve"),
    ("ORD-102", "My dessert was missing from the bag.", "approve"),
    ("ORD-103", "I changed my mind, I don't want it anymore.", "deny"),
    ("ORD-104", "Delivery came 70 minutes late.", "approve"),
    ("ORD-105", "Food was fine but I ordered by mistake yesterday.", "deny"),
    ("ORD-106", "They sent paneer instead of chicken.", "approve"),
]


def main():
    with httpx.Client(base_url=BASE_URL, timeout=60) as http_client:
        api_key = http_client.post("/api/eval/team", json={"rpm": 600}).json()["api_key"]
        headers = {"Authorization": f"Bearer {api_key}"}
        available_models = [model["id"] for model in http_client.get("/v1/models", headers=headers).json()["data"]
                            if model["id"] != "auto"]
        models = REQUESTED_MODELS or available_models[:2]
        print("models:", models)

        for system_prompt, note in ((SYSTEM_V1, "terse"), (SYSTEM_V2, "explicit refund policy")):
            version = http_client.post("/api/prompts/refund-triage/versions", headers=headers, json={
                "messages": [{"role": "system", "content": system_prompt},
                             {"role": "user", "content": USER_TEMPLATE}],
                # Reasoning models (gpt-oss, Gemini 2.5) think before answering, so leave room for that
                "parameters": {"temperature": 0, "max_tokens": 1024, "reasoning_effort": "low"},
                "note": note}).json()
            print(f"created v{version['version']} (live={version['live']}): {note}")

        http_client.post("/api/datasets", headers=headers, json={"name": "refund-golden", "cases": [
            {"variables": {"order_id": order_id, "complaint": complaint}, "expected": expected}
            for order_id, complaint, expected in CASES]})
        run = http_client.post("/api/evals", headers=headers, json={
            "prompt": "refund-triage", "versions": [1, 2], "models": models,
            "dataset": "refund-golden", "scorer": "exact"}).json()
        print(f"eval run {run['id']} queued, {run['total_jobs']} calls")

        while True:
            report = http_client.get(f"/api/evals/{run['id']}", headers=headers,
                                     params={"include_results": False}).json()
            print(f"  {report['status']} {report['progress']}")
            if report["status"] in ("done", "failed"):
                break
            time.sleep(2)
        if report["status"] == "failed":
            print("failed:", report["error"])
            return

        print(f"\n{'rank':<5}{'version':<9}{'model':<28}{'accuracy':>9}{'answered':>9}"
              f"{'p50 ms':>9}{'p95 ms':>9}{'cost ₹':>12}{'errors':>8}")
        for row in report["summary"]:
            answered = row.get("accuracy_answered")
            print(f"{row['rank']:<5}{'v' + str(row['version']):<9}{row['model']:<28}{row['accuracy']:>9.2f}"
                  f"{answered if answered is not None else 0:>9.2f}"
                  f"{row['p50_latency_ms'] or 0:>9.0f}{row['p95_latency_ms'] or 0:>9.0f}"
                  f"{row['total_cost_inr']:>12.6f}{row['errors']:>8}")

        winner = report["recommendation"]
        live_version = http_client.get("/api/prompts/refund-triage", headers=headers).json()["live_version"]
        if winner["version"] == live_version:
            print(f"\nv{live_version} is live and won (or tied); nothing to promote")
            return
        promotion = http_client.post("/api/prompts/refund-triage/promote", headers=headers, json={
            "version": winner["version"], "eval_run_id": run["id"],
            "reason": f"eval winner on {winner['model']}: accuracy {winner['accuracy']}"}).json()
        print(f"\npromoted v{promotion['live_version']} (was v{promotion['previous_version']})")

        response = http_client.post("/v1/chat/completions", headers=headers, json={
            "model": "auto", "prompt": {"name": "refund-triage",
                                        "variables": {"order_id": "ORD-200", "complaint": "Pizza arrived cold"}}})
        if response.status_code != 200:
            # Right after an eval burst, free tiers often answer 429 for a minute
            print("live call failed:", response.status_code, response.json().get("error", {}).get("message"))
            return
        print("live call:", response.headers.get("x-tomato-prompt"), "->",
              response.json()["choices"][0]["message"]["content"])


main()
