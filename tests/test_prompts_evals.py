import json
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import select, update

from app.db import SessionLocal
from app.evals import EvalWorker, score_output, summarize_results
from app.main import app
from app.models import EvalResult, EvalRun
from app.providers.mock import MockProvider
from app.tasks import drain

TEMPLATE_V1 = [{"role": "system", "content": "You are a refund triage bot (v1)."},
               {"role": "user", "content": "Order {{order_id}}: {{complaint}}. Reply approve or deny."}]
TEMPLATE_V2 = [{"role": "system", "content": "You are a refund triage bot (v2). Approve cold or missing food."},
               {"role": "user", "content": "Order {{order_id}}: {{complaint}}. Reply approve or deny."}]
CASES = [
    {"variables": {"order_id": "ORD-1", "complaint": "food arrived cold"}, "expected": "approve"},
    {"variables": {"order_id": "ORD-2", "complaint": "item missing"}, "expected": "approve"},
    {"variables": {"order_id": "ORD-3", "complaint": "changed my mind"}, "expected": "deny"},
]


class TriageMock(MockProvider):
    """Answers like a model whose quality depends on the prompt: v2 gets everything right,
    v1 approves everything. `always_correct` models ignore the prompt version."""

    def __init__(self, name, models, always_correct=False):
        super().__init__(name, models)
        self.always_correct = always_correct
        self.bodies: list[dict] = []

    async def complete(self, body):
        self.bodies.append(body)
        response = await super().complete(body)
        system_text = body["messages"][0]["content"]
        user_text = body["messages"][-1]["content"]
        knows_policy = self.always_correct or "(v2)" in system_text
        if knows_policy:
            answer = "deny" if "changed my mind" in user_text else "approve"
        else:
            answer = "approve"
        response["choices"][0]["message"]["content"] = answer
        return response


def install_triage_mocks():
    registry = app.state.registry
    cheap_model = TriageMock("mock", registry.providers["mock"].models)
    smart_model = TriageMock("mock-b", registry.providers["mock-b"].models, always_correct=True)
    registry.providers["mock"], registry.providers["mock-b"] = cheap_model, smart_model
    return cheap_model, smart_model


def auth(api_key):
    return {"Authorization": f"Bearer {api_key}"}


async def new_key(client, **team_settings):
    return (await client.post("/api/eval/team", json=team_settings)).json()["api_key"]


async def add_version(client, api_key, name="refund-triage", messages=TEMPLATE_V1, **extra):
    response = await client.post(f"/api/prompts/{name}/versions", headers=auth(api_key),
                                 json={"messages": messages, **extra})
    assert response.status_code == 200, response.text
    return response.json()


async def chat_with_prompt(client, api_key, prompt, **extra):
    response = await client.post("/v1/chat/completions", headers=auth(api_key),
                                 json={"model": "auto", "prompt": prompt, **extra})
    await drain()
    return response


async def run_until_finished(run_id: str) -> None:
    """Other tests may leave queued runs behind; keep working until this one is finished."""
    for _ in range(20):
        async with SessionLocal() as session:
            eval_run = await session.get(EvalRun, run_id)
        if eval_run.status in ("done", "failed") and eval_run.summary is not None:
            return
        await app.state.eval_worker.run_once()
    raise AssertionError(f"eval run {run_id} did not finish")


# ---------- registry ----------

@pytest.mark.asyncio
async def test_first_version_goes_live_and_variables_are_extracted(client):
    api_key = await new_key(client)
    created = await add_version(client, api_key, note="initial")
    assert created["version"] == 1 and created["live"] is True
    assert created["variables"] == ["order_id", "complaint"]
    second = await add_version(client, api_key, messages=TEMPLATE_V2)
    assert second["version"] == 2 and second["live"] is False  # new versions never go live by themselves
    detail = (await client.get("/api/prompts/refund-triage", headers=auth(api_key))).json()
    assert detail["live_version"] == 1
    assert [version["version"] for version in detail["versions"]] == [1, 2]
    assert detail["promotions"][0]["to_version"] == 1 and detail["promotions"][0]["reason"] == "first version"


@pytest.mark.asyncio
async def test_chat_uses_live_version_and_promotion_is_immediate(client):
    cheap_model, _ = install_triage_mocks()
    api_key = await new_key(client)
    await add_version(client, api_key)
    await add_version(client, api_key, messages=TEMPLATE_V2)
    variables = {"order_id": "ORD-9", "complaint": "food arrived cold"}

    response = await chat_with_prompt(client, api_key, {"name": "refund-triage", "variables": variables})
    assert response.status_code == 200
    assert response.headers["x-tomato-prompt"] == "refund-triage@1"
    sent_messages = cheap_model.bodies[-1]["messages"]
    assert sent_messages[1]["content"] == "Order ORD-9: food arrived cold. Reply approve or deny."
    assert "prompt" not in cheap_model.bodies[-1]  # registry fields never reach the provider

    promotion = await client.post("/api/prompts/refund-triage/promote", headers=auth(api_key),
                                  json={"version": 2, "reason": "better on cold food"})
    assert promotion.json() == {"name": "refund-triage", "live_version": 2, "previous_version": 1}
    response = await chat_with_prompt(client, api_key, {"name": "refund-triage", "variables": variables})
    assert response.headers["x-tomato-prompt"] == "refund-triage@2"  # no deploy, no wait

    await client.post("/api/prompts/refund-triage/promote", headers=auth(api_key), json={"version": 1})
    response = await chat_with_prompt(client, api_key, {"name": "refund-triage", "variables": variables})
    assert response.headers["x-tomato-prompt"] == "refund-triage@1"  # rollback
    history = (await client.get("/api/prompts/refund-triage", headers=auth(api_key))).json()["promotions"]
    assert [(entry["from_version"], entry["to_version"]) for entry in history] == [(2, 1), (1, 2), (None, 1)]


@pytest.mark.asyncio
async def test_pinned_version_and_string_form(client):
    api_key = await new_key(client)
    await add_version(client, api_key)
    await add_version(client, api_key, messages=TEMPLATE_V2)
    variables = {"order_id": "ORD-1", "complaint": "x"}
    response = await chat_with_prompt(client, api_key, {"name": "refund-triage", "version": 2, "variables": variables})
    assert response.headers["x-tomato-prompt"] == "refund-triage@2"
    response = await chat_with_prompt(client, api_key, "refund-triage", prompt_variables=variables)
    assert response.headers["x-tomato-prompt"] == "refund-triage@1"


@pytest.mark.asyncio
async def test_version_model_and_parameters_apply_but_request_wins(client):
    cheap_model, smart_model = install_triage_mocks()
    api_key = await new_key(client)
    await add_version(client, api_key, model="mock-smart", parameters={"temperature": 0.1, "max_tokens": 50})
    variables = {"order_id": "ORD-1", "complaint": "x"}
    response = await chat_with_prompt(client, api_key, {"name": "refund-triage", "variables": variables})
    assert response.headers["x-tomato-model"] == "mock-smart"
    assert smart_model.bodies[-1]["temperature"] == 0.1 and smart_model.bodies[-1]["max_tokens"] == 50
    response = await client.post("/v1/chat/completions", headers=auth(api_key), json={
        "model": "mock-fast", "temperature": 0.9,
        "prompt": {"name": "refund-triage", "variables": variables}})
    assert response.headers["x-tomato-model"] == "mock-fast"
    assert cheap_model.bodies[-1]["temperature"] == 0.9


@pytest.mark.asyncio
async def test_caller_messages_are_appended_after_the_template(client):
    cheap_model, _ = install_triage_mocks()
    api_key = await new_key(client)
    await add_version(client, api_key)
    await chat_with_prompt(client, api_key, {"name": "refund-triage", "variables": {"order_id": "1", "complaint": "x"}},
                           messages=[{"role": "user", "content": "follow-up question"}])
    assert [message["content"] for message in cheap_model.bodies[-1]["messages"]][-1] == "follow-up question"
    assert len(cheap_model.bodies[-1]["messages"]) == 3


@pytest.mark.asyncio
async def test_prompt_errors(client):
    api_key = await new_key(client)
    other_team_key = await new_key(client)
    await add_version(client, api_key)
    response = await chat_with_prompt(client, api_key, {"name": "refund-triage", "variables": {"order_id": "1"}})
    assert response.status_code == 400 and "complaint" in response.json()["error"]["message"]
    response = await chat_with_prompt(client, api_key, {"name": "nope", "variables": {}})
    assert response.status_code == 404 and response.json()["error"]["code"] == "prompt_not_found"
    response = await chat_with_prompt(client, other_team_key, {"name": "refund-triage", "variables": {}})
    assert response.status_code == 404  # prompts are per team
    response = await chat_with_prompt(client, api_key, {"name": "refund-triage", "version": 7, "variables": {}})
    assert response.status_code == 404
    bad_template = await client.post("/api/prompts/refund-triage/versions", headers=auth(api_key),
                                     json={"messages": [{"role": "robot", "content": "x"}]})
    assert bad_template.status_code == 400
    bad_name = await client.post("/api/prompts/Bad Name!/versions", headers=auth(api_key),
                                 json={"messages": TEMPLATE_V1})
    assert bad_name.status_code == 400
    bad_promotion = await client.post("/api/prompts/refund-triage/promote", headers=auth(api_key),
                                      json={"version": 9})
    assert bad_promotion.status_code == 404


@pytest.mark.asyncio
async def test_render_preview(client):
    api_key = await new_key(client)
    await add_version(client, api_key)
    response = await client.post("/api/prompts/refund-triage/render", headers=auth(api_key),
                                 json={"variables": {"order_id": "ORD-5", "complaint": "late"}})
    assert response.json()["messages"][1]["content"] == "Order ORD-5: late. Reply approve or deny."


@pytest.mark.asyncio
async def test_prompt_version_recorded_in_trace(client):
    api_key = await new_key(client)
    await add_version(client, api_key)
    response = await chat_with_prompt(client, api_key, {"name": "refund-triage",
                                                        "variables": {"order_id": "1", "complaint": "x"}})
    while await app.state.trace_worker.run_once():
        pass
    trace = (await client.get(f"/api/traces/{response.headers['x-request-id']}")).json()
    assert trace["prompt_name"] == "refund-triage" and trace["prompt_version"] == 1


# ---------- datasets and eval runs ----------

async def setup_eval(client, api_key):
    await add_version(client, api_key)
    await add_version(client, api_key, messages=TEMPLATE_V2)
    response = await client.post("/api/datasets", headers=auth(api_key), json={"name": "triage-golden", "cases": CASES})
    assert response.json() == {"name": "triage-golden", "cases": 3}
    response = await client.post("/api/evals", headers=auth(api_key), json={
        "prompt": "refund-triage", "versions": [1, 2], "models": ["mock-fast", "mock-smart"],
        "dataset": "triage-golden", "scorer": "exact"})
    assert response.status_code == 200, response.text
    assert response.json()["total_jobs"] == 12 and response.json()["status"] == "queued"
    return response.json()["id"]


@pytest.mark.asyncio
async def test_eval_run_compares_versions_and_models(client):
    install_triage_mocks()
    api_key = await new_key(client)
    run_id = await setup_eval(client, api_key)
    await run_until_finished(run_id)
    report = (await client.get(f"/api/evals/{run_id}", headers=auth(api_key))).json()
    assert report["status"] == "done" and report["progress"] == "12/12"

    accuracy = {(row["version"], row["model"]): row["accuracy"] for row in report["summary"]}
    assert accuracy == {(1, "mock-fast"): pytest.approx(2 / 3, abs=1e-3), (2, "mock-fast"): 1.0,
                        (1, "mock-smart"): 1.0, (2, "mock-smart"): 1.0}
    # Ties on accuracy go to the cheaper model
    assert report["recommendation"]["version"] == 2 and report["recommendation"]["model"] == "mock-fast"
    for row in report["summary"]:
        assert row["p50_latency_ms"] is not None and row["total_cost_inr"] > 0 and row["errors"] == 0
    smart_cost = next(row for row in report["summary"] if row["model"] == "mock-smart")["avg_cost_inr"]
    fast_cost = next(row for row in report["summary"] if row["model"] == "mock-fast")["avg_cost_inr"]
    assert smart_cost > fast_cost

    assert len(report["results"]) == 12
    assert all(result["served_by"].endswith(result["model"]) for result in report["results"])
    wrong = [result for result in report["results"] if result["score"] == 0]
    assert [(result["case"], result["version"], result["model"]) for result in wrong] == [(2, 1, "mock-fast")]

    # Every eval call is a traced gateway request, grouped by session
    while await app.state.trace_worker.run_once():
        pass
    traces = (await client.get("/api/traces", params={"session": f"eval:{run_id}"})).json()["data"]
    assert len(traces) == 12 and {trace["prompt_version"] for trace in traces} == {1, 2}
    # Eval calls count against the team's budget like any other traffic
    usage = (await client.get("/v1/usage", headers=auth(api_key))).json()
    assert usage["spent_inr"] == pytest.approx(sum(row["total_cost_inr"] for row in report["summary"]), rel=1e-6)

    promotion = await client.post("/api/prompts/refund-triage/promote", headers=auth(api_key),
                                  json={"version": 2, "eval_run_id": run_id, "reason": "eval winner"})
    assert promotion.status_code == 200
    history = (await client.get("/api/prompts/refund-triage", headers=auth(api_key))).json()["promotions"]
    assert history[0]["eval_run_id"] == run_id


@pytest.mark.asyncio
async def test_eval_does_not_fall_back_to_other_models(client):
    install_triage_mocks()
    api_key = await new_key(client)
    await add_version(client, api_key)
    await client.post("/api/datasets", headers=auth(api_key), json={"name": "one", "cases": CASES[:1]})

    class Down(MockProvider):
        async def complete(self, body):
            from app.providers.base import ProviderError
            raise ProviderError(503, "down")

    app.state.registry.providers["mock-b"] = Down("mock-b", ["mock-smart"])
    run_id = (await client.post("/api/evals", headers=auth(api_key), json={
        "prompt": "refund-triage", "versions": [1], "models": ["mock-smart"], "dataset": "one"})).json()["id"]
    await run_until_finished(run_id)
    report = (await client.get(f"/api/evals/{run_id}", headers=auth(api_key))).json()
    [result] = report["results"]
    assert result["error"].startswith("503") and result["score"] == 0  # measured, not hidden by fallback
    assert report["summary"][0]["errors"] == 1


@pytest.mark.asyncio
async def test_crashed_run_resumes_without_redoing_finished_jobs(client):
    cheap_model, smart_model = install_triage_mocks()
    api_key = await new_key(client)
    run_id = await setup_eval(client, api_key)
    worker = app.state.eval_worker
    await run_until_finished(run_id)
    # Simulate a crash halfway: drop half the results and mark the run as running with an old heartbeat
    async with SessionLocal() as session:
        results = (await session.scalars(select(EvalResult).where(EvalResult.run_id == run_id))).all()
        for result in results[6:]:
            await session.delete(result)
        await session.execute(update(EvalRun).where(EvalRun.id == run_id).values(
            status="running", summary=None, completed_jobs=6,
            heartbeat_at=datetime.now(timezone.utc) - timedelta(hours=1)))
        await session.commit()
    calls_before = len(cheap_model.bodies) + len(smart_model.bodies)
    await run_until_finished(run_id)
    assert len(cheap_model.bodies) + len(smart_model.bodies) - calls_before == 6  # only the missing jobs
    report = (await client.get(f"/api/evals/{run_id}", headers=auth(api_key))).json()
    assert report["status"] == "done" and len(report["results"]) == 12


@pytest.mark.asyncio
async def test_two_workers_never_claim_the_same_run(client):
    api_key = await new_key(client)
    await setup_eval(client, api_key)
    first_worker = EvalWorker(app, app.state.settings)
    second_worker = EvalWorker(app, app.state.settings)
    first_claim = await first_worker.claim_next()
    second_claim = await second_worker.claim_next()
    assert first_claim is not None and second_claim is None


@pytest.mark.asyncio
async def test_eval_validation(client):
    api_key = await new_key(client)
    await add_version(client, api_key)
    await client.post("/api/datasets", headers=auth(api_key), json={"name": "ds", "cases": CASES})
    duplicate = await client.post("/api/datasets", headers=auth(api_key), json={"name": "ds", "cases": CASES})
    assert duplicate.status_code == 409
    base = {"prompt": "refund-triage", "versions": [1], "models": ["mock-fast"], "dataset": "ds"}
    for overrides, expected_code in [({"models": ["gpt-9"]}, "unknown_model"), ({"versions": [5]}, "version_not_found"),
                                     ({"scorer": "vibes"}, "invalid_scorer"), ({"dataset": "nope"}, "dataset_not_found")]:
        response = await client.post("/api/evals", headers=auth(api_key), json={**base, **overrides})
        assert response.json()["error"]["code"] == expected_code
    other_team_key = await new_key(client)
    run_id = (await client.post("/api/evals", headers=auth(api_key), json=base)).json()["id"]
    assert (await client.get(f"/api/evals/{run_id}", headers=auth(other_team_key))).status_code == 404


@pytest.mark.asyncio
async def test_empty_output_is_reported_not_scored_as_wrong(client):
    api_key = await new_key(client)
    await add_version(client, api_key)
    await client.post("/api/datasets", headers=auth(api_key), json={"name": "one-case", "cases": CASES[:1]})

    class ThinksTooLong(MockProvider):
        async def complete(self, body):
            response = await super().complete(body)
            response["choices"][0]["message"]["content"] = ""
            response["choices"][0]["finish_reason"] = "length"
            return response

    app.state.registry.providers["mock"] = ThinksTooLong("mock", ["mock-fast"])
    run_id = (await client.post("/api/evals", headers=auth(api_key), json={
        "prompt": "refund-triage", "versions": [1], "models": ["mock-fast"], "dataset": "one-case"})).json()["id"]
    await run_until_finished(run_id)
    report = (await client.get(f"/api/evals/{run_id}", headers=auth(api_key))).json()
    assert "finish_reason=length" in report["results"][0]["error"]
    assert report["summary"][0]["errors"] == 1


# ---------- scorers ----------

@pytest.mark.parametrize("scorer,output,expected,score", [
    ("exact", " Approve ", "approve", 1.0),
    ("exact", "approve it", "approve", 0.0),
    ("contains", "I would approve this refund", "approve", 1.0),
    ("regex", "Refund: ₹250", r"₹\s?250", 1.0),
    ("json_fields", '{"decision": "approve", "amount": 250}', {"decision": "approve", "amount": 250}, 1.0),
    ("json_fields", '```json\n{"decision": "deny", "amount": 250}\n```', {"decision": "approve", "amount": 250}, 0.5),
    ("json_fields", "not json", {"decision": "approve"}, 0.0),
    ("auto", '{"decision": "approve"}', {"decision": "approve"}, 1.0),
    ("auto", "yes, approve", "approve", 1.0),
    ("exact", None, "approve", 0.0),
])
def test_scorers(scorer, output, expected, score):
    assert score_output(scorer, output, expected) == score


def test_summary_ranking():
    def result(version, model, score, cost, latency):
        return EvalResult(version=version, model=model, score=score, cost_inr=cost, latency_ms=latency,
                          total_tokens=10, error=None)
    rows = summarize_results([result(1, "a", 1.0, 5.0, 10), result(1, "b", 1.0, 1.0, 50), result(2, "a", 0.5, 0.1, 5)])
    assert [(row["version"], row["model"], row["rank"]) for row in rows] == [(1, "b", 1), (1, "a", 2), (2, "a", 3)]
    assert json.dumps(rows)  # report is JSON-serializable
