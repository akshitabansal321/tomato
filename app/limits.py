"""Per-key requests-per-minute and per-team token / ₹ budgets.

admit()  one atomic step before the provider call:
         1. RPM, sliding window: prev_window * (1 - elapsed_fraction) + current_window
         2. budget: reject when spent + reserved >= budget
         3. if both pass: count the request and reserve the estimated cost
         Nothing is counted for a rejected request.
settle() after the response, off the hot path: release the reservation and add the
         actual cost computed from the provider's own usage numbers.

Reservations stop concurrent requests from all passing the check at once and overshooting.
The most a team can go over is the gap between one request's estimate and its real cost.
"""
import asyncio
import logging
import math
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone

from redis.exceptions import RedisError

log = logging.getLogger("tomato.limits")

OK, RPM_EXCEEDED, INR_EXCEEDED, TOKENS_EXCEEDED = 0, 1, 2, 3
WINDOW_S = 60


@dataclass
class Decision:
    code: int
    rpm_limit: int
    rpm_used: float
    retry_after_s: int
    spent_inr: float
    spent_tokens: int

    @property
    def ok(self) -> bool:
        return self.code == OK

    @property
    def rpm_remaining(self) -> int:
        return max(0, math.floor(self.rpm_limit - self.rpm_used))


def period_id(period: str, now: float) -> str:
    if period == "total":
        return "all"
    return datetime.fromtimestamp(now, timezone.utc).strftime("%Y%m")


def _retry_after(rpm_limit: int, current_window_count: float, previous_window_count: float,
                 window_elapsed_fraction: float) -> int:
    """Seconds until one more request fits in the sliding window."""
    if current_window_count + 1 > rpm_limit or previous_window_count <= 0:
        wait_s = (1 - window_elapsed_fraction) * WINDOW_S  # current window alone is full: wait for it to roll over
    else:
        needed_fraction = 1 - (rpm_limit - 1 - current_window_count) / previous_window_count
        wait_s = max(0.0, needed_fraction - window_elapsed_fraction) * WINDOW_S
    return max(1, math.ceil(wait_s))


_ADMIT_LUA = """
local rpm_limit               = tonumber(ARGV[1])
local window_elapsed_fraction = tonumber(ARGV[2])
local budget_inr              = tonumber(ARGV[3])
local budget_tokens           = tonumber(ARGV[4])
local current_window_count    = tonumber(redis.call('GET', KEYS[1]) or '0')
local previous_window_count   = tonumber(redis.call('GET', KEYS[2]) or '0')
local spent_inr               = tonumber(redis.call('GET', KEYS[3]) or '0')
local reserved_inr            = tonumber(redis.call('GET', KEYS[4]) or '0')
local spent_tokens            = tonumber(redis.call('GET', KEYS[5]) or '0')
local reserved_tokens         = tonumber(redis.call('GET', KEYS[6]) or '0')
local code = 0
if previous_window_count * (1 - window_elapsed_fraction) + current_window_count + 1 > rpm_limit then code = 1
elseif budget_inr >= 0 and spent_inr + math.max(reserved_inr, 0) >= budget_inr then code = 2
elseif budget_tokens >= 0 and spent_tokens + math.max(reserved_tokens, 0) >= budget_tokens then code = 3
end
if code == 0 then
  redis.call('INCR', KEYS[1]); redis.call('EXPIRE', KEYS[1], 120)
  current_window_count = current_window_count + 1
  redis.call('INCRBYFLOAT', KEYS[4], ARGV[5]); redis.call('EXPIRE', KEYS[4], 600)
  redis.call('INCRBY', KEYS[6], ARGV[6]); redis.call('EXPIRE', KEYS[6], 600)
end
return {code, tostring(current_window_count), tostring(previous_window_count), tostring(spent_inr), tostring(spent_tokens)}
"""


class RedisLimits:
    def __init__(self, redis, prefix: str = ""):
        self.redis = redis
        self.key_prefix = prefix
        self._admit = redis.register_script(_ADMIT_LUA)

    def _budget_keys(self, team: str, period: str) -> list[str]:
        base_key = f"{self.key_prefix}bud:{team}:{period}"
        return [f"{base_key}:inr", f"{base_key}:inr_res", f"{base_key}:tok", f"{base_key}:tok_res"]

    async def admit(self, key_id, rpm, team, period, budget_inr, budget_tokens, estimated_cost_inr, estimated_tokens, now):
        window_index = int(now // WINDOW_S)
        window_elapsed_fraction = (now % WINDOW_S) / WINDOW_S
        keys = [f"{self.key_prefix}rl:{key_id}:{window_index}", f"{self.key_prefix}rl:{key_id}:{window_index - 1}",
                *self._budget_keys(team, period)]
        code, current_window_count, previous_window_count, spent_inr, spent_tokens = await self._admit(keys=keys, args=[
            rpm, window_elapsed_fraction, -1 if budget_inr is None else budget_inr,
            -1 if budget_tokens is None else budget_tokens, f"{estimated_cost_inr:.10f}", estimated_tokens])
        return (int(code), float(current_window_count), float(previous_window_count), window_elapsed_fraction,
                float(spent_inr), int(float(spent_tokens)))

    async def settle(self, team, period, estimated_cost_inr, estimated_tokens, actual_inr, actual_tokens):
        spent_inr_key, reserved_inr_key, spent_tokens_key, reserved_tokens_key = self._budget_keys(team, period)
        pipeline = self.redis.pipeline(transaction=False)
        pipeline.incrbyfloat(reserved_inr_key, -estimated_cost_inr)
        pipeline.incrby(reserved_tokens_key, -estimated_tokens)
        pipeline.incrbyfloat(spent_inr_key, actual_inr)
        pipeline.incrby(spent_tokens_key, actual_tokens)
        pipeline.expire(spent_inr_key, 40 * 86400)
        pipeline.expire(spent_tokens_key, 40 * 86400)
        await pipeline.execute()

    async def spent(self, team, period):
        spent_inr_key, _, spent_tokens_key, _ = self._budget_keys(team, period)
        spent_inr, spent_tokens = await self.redis.mget(spent_inr_key, spent_tokens_key)
        return float(spent_inr or 0), int(float(spent_tokens or 0))


class MemoryLimits:
    """Same behavior in process memory. Used by tests and while Redis is unreachable."""

    def __init__(self):
        self.request_counts: dict[str, int] = defaultdict(int)
        self.budget_counters: dict[str, float] = defaultdict(float)

    async def admit(self, key_id, rpm, team, period, budget_inr, budget_tokens, estimated_cost_inr, estimated_tokens, now):
        window_index = int(now // WINDOW_S)
        window_elapsed_fraction = (now % WINDOW_S) / WINDOW_S
        current_window_count = self.request_counts[f"{key_id}:{window_index}"]
        previous_window_count = self.request_counts[f"{key_id}:{window_index - 1}"]
        budget_key_prefix = f"{team}:{period}"
        spent_inr = self.budget_counters[budget_key_prefix + ":inr"]
        spent_tokens = int(self.budget_counters[budget_key_prefix + ":tok"])
        reserved_inr = max(0, self.budget_counters[budget_key_prefix + ":inr_res"])
        reserved_tokens = max(0, self.budget_counters[budget_key_prefix + ":tok_res"])
        if previous_window_count * (1 - window_elapsed_fraction) + current_window_count + 1 > rpm:
            code = RPM_EXCEEDED
        elif budget_inr is not None and spent_inr + reserved_inr >= budget_inr:
            code = INR_EXCEEDED
        elif budget_tokens is not None and spent_tokens + reserved_tokens >= budget_tokens:
            code = TOKENS_EXCEEDED
        else:
            code = OK
            current_window_count += 1
            self.request_counts[f"{key_id}:{window_index}"] = current_window_count
            self.budget_counters[budget_key_prefix + ":inr_res"] += estimated_cost_inr
            self.budget_counters[budget_key_prefix + ":tok_res"] += estimated_tokens
        return (code, float(current_window_count), float(previous_window_count), window_elapsed_fraction,
                spent_inr, spent_tokens)

    async def settle(self, team, period, estimated_cost_inr, estimated_tokens, actual_inr, actual_tokens):
        budget_key_prefix = f"{team}:{period}"
        self.budget_counters[budget_key_prefix + ":inr_res"] -= estimated_cost_inr
        self.budget_counters[budget_key_prefix + ":tok_res"] -= estimated_tokens
        self.budget_counters[budget_key_prefix + ":inr"] += actual_inr
        self.budget_counters[budget_key_prefix + ":tok"] += actual_tokens

    async def spent(self, team, period):
        budget_key_prefix = f"{team}:{period}"
        return self.budget_counters[budget_key_prefix + ":inr"], int(self.budget_counters[budget_key_prefix + ":tok"])


class Limits:
    def __init__(self, primary, backup: MemoryLimits | None = None, period: str = "month", clock=time.time):
        self.primary = primary
        self.backup = backup
        self.period = period
        self.clock = clock
        self._warned = False

    async def _call(self, method_name, *args):
        try:
            return await getattr(self.primary, method_name)(*args)
        except (RedisError, OSError, asyncio.TimeoutError) as error:
            if self.backup is None:
                raise
            if not self._warned:
                log.warning("limits: redis unavailable (%s), using per-process limits", error)
                self._warned = True
            return await getattr(self.backup, method_name)(*args)

    async def admit(self, key_id: str, rpm: int, team_id: str, budget_inr: float | None,
                    budget_tokens: int | None, estimated_cost_inr: float, estimated_tokens: int) -> Decision:
        now = self.clock()
        (code, current_window_count, previous_window_count, window_elapsed_fraction,
         spent_inr, spent_tokens) = await self._call(
            "admit", key_id, rpm, team_id, period_id(self.period, now),
            budget_inr, budget_tokens, estimated_cost_inr, estimated_tokens, now)
        rpm_used = previous_window_count * (1 - window_elapsed_fraction) + current_window_count
        retry_after_s = (_retry_after(rpm, current_window_count, previous_window_count, window_elapsed_fraction)
                         if code == RPM_EXCEEDED else 0)
        return Decision(code, rpm, rpm_used, retry_after_s, spent_inr, spent_tokens)

    async def settle(self, team_id: str, estimated_cost_inr: float, estimated_tokens: int,
                     actual_inr: float, actual_tokens: int, at: float) -> None:
        await self._call("settle", team_id, period_id(self.period, at),
                         estimated_cost_inr, estimated_tokens, actual_inr, actual_tokens)

    async def spent(self, team_id: str) -> tuple[float, int]:
        return await self._call("spent", team_id, period_id(self.period, self.clock()))
