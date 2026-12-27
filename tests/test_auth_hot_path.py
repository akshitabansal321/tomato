import asyncio

import pytest

from app import auth

pytestmark = pytest.mark.asyncio


@pytest.fixture
def counted_lookups(monkeypatch):
    """Counts database lookups (slowly, so concurrent requests really overlap)."""
    calls = []
    original_lookup = auth._lookup

    async def slow_counting_lookup(key_hash):
        calls.append(key_hash)
        await asyncio.sleep(0.05)
        return await original_lookup(key_hash)

    monkeypatch.setattr(auth, "_lookup", slow_counting_lookup)
    auth.invalidate_auth_cache()
    return calls


async def new_key(client):
    return (await client.post("/api/eval/team", json={})).json()["api_key"]


async def test_a_burst_with_one_new_key_makes_one_database_lookup(client, counted_lookups):
    api_key = await new_key(client)
    responses = await asyncio.gather(*(client.get("/v1/models", headers={"Authorization": f"Bearer {api_key}"})
                                       for _ in range(20)))
    assert all(response.status_code == 200 for response in responses)
    assert len(counted_lookups) == 1
    await client.get("/v1/models", headers={"Authorization": f"Bearer {api_key}"})
    assert len(counted_lookups) == 1  # now served from the cache


async def test_different_keys_are_looked_up_separately(client, counted_lookups):
    keys = [await new_key(client) for _ in range(3)]
    await asyncio.gather(*(client.get("/v1/models", headers={"Authorization": f"Bearer {key}"}) for key in keys * 4))
    assert len(counted_lookups) == 3


async def test_invalid_key_burst_is_one_lookup_and_rejected(client, counted_lookups):
    responses = await asyncio.gather(*(client.get("/v1/models", headers={"Authorization": "Bearer tk-not-real"})
                                       for _ in range(10)))
    assert {response.status_code for response in responses} == {401}
    assert len(counted_lookups) == 1


async def test_warmup_loads_existing_keys_so_first_requests_skip_the_database(client, counted_lookups):
    api_key = await new_key(client)
    assert await auth.warm_auth_cache() >= 1
    response = await client.get("/v1/models", headers={"Authorization": f"Bearer {api_key}"})
    assert response.status_code == 200 and counted_lookups == []


async def test_cache_size_is_bounded(client, monkeypatch):
    monkeypatch.setattr(auth, "_MAX_CACHED_KEYS", 5)
    auth.invalidate_auth_cache()
    for number in range(12):
        await client.get("/v1/models", headers={"Authorization": f"Bearer tk-random-{number}"})
    assert len(auth._cache) <= 5


async def test_one_caller_giving_up_does_not_break_the_others(client, monkeypatch):
    auth.invalidate_auth_cache()
    api_key = await new_key(client)
    original_lookup = auth._lookup

    async def slow_lookup(key_hash):
        await asyncio.sleep(0.1)
        return await original_lookup(key_hash)

    monkeypatch.setattr(auth, "_lookup", slow_lookup)
    headers = {"Authorization": f"Bearer {api_key}"}
    impatient = asyncio.create_task(client.get("/v1/models", headers=headers))
    patient = asyncio.create_task(client.get("/v1/models", headers=headers))
    await asyncio.sleep(0.02)
    impatient.cancel()
    assert (await patient).status_code == 200
