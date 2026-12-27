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


def _retry_after(limit: int, curr: float, prev: float, frac: float) -> int:
    """Seconds until one more request fits in the sliding window."""
    if curr + 1 > limit or prev <= 0:
        wait = (1 - frac) * WINDOW_S  # current window alone is full: wait for it to roll over
    else:
        need = 1 - (limit - 1 - curr) / prev
        wait = max(0.0, need - frac) * WINDOW_S
    return max(1, math.ceil(wait))


_ADMIT_LUA = """
local limit = tonumber(ARGV[1])
local frac  = tonumber(ARGV[2])
local b_inr = tonumber(ARGV[3])
local b_tok = tonumber(ARGV[4])
local curr  = tonumber(redis.call('GET', KEYS[1]) or '0')
local prev  = tonumber(redis.call('GET', KEYS[2]) or '0')
local s_inr = tonumber(redis.call('GET', KEYS[3]) or '0')
local r_inr = tonumber(redis.call('GET', KEYS[4]) or '0')
local s_tok = tonumber(redis.call('GET', KEYS[5]) or '0')
local r_tok = tonumber(redis.call('GET', KEYS[6]) or '0')
local code = 0
if prev * (1 - frac) + curr + 1 > limit then code = 1
elseif b_inr >= 0 and s_inr + math.max(r_inr, 0) >= b_inr then code = 2
elseif b_tok >= 0 and s_tok + math.max(r_tok, 0) >= b_tok then code = 3
end
if code == 0 then
  redis.call('INCR', KEYS[1]); redis.call('EXPIRE', KEYS[1], 120)
  curr = curr + 1
  redis.call('INCRBYFLOAT', KEYS[4], ARGV[5]); redis.call('EXPIRE', KEYS[4], 600)
  redis.call('INCRBY', KEYS[6], ARGV[6]); redis.call('EXPIRE', KEYS[6], 600)
end
return {code, tostring(curr), tostring(prev), tostring(s_inr), tostring(s_tok)}
"""


class RedisLimits:
    def __init__(self, redis, prefix: str = ""):
        self.r = redis
        self.p = prefix
        self._admit = redis.register_script(_ADMIT_LUA)

    def _bk(self, team: str, period: str) -> list[str]:
        base = f"{self.p}bud:{team}:{period}"
        return [f"{base}:inr", f"{base}:inr_res", f"{base}:tok", f"{base}:tok_res"]

    async def admit(self, key_id, rpm, team, period, budget_inr, budget_tokens, est_inr, est_tok, now):
        win = int(now // WINDOW_S)
        frac = (now % WINDOW_S) / WINDOW_S
        keys = [f"{self.p}rl:{key_id}:{win}", f"{self.p}rl:{key_id}:{win - 1}", *self._bk(team, period)]
        code, curr, prev, s_inr, s_tok = await self._admit(keys=keys, args=[
            rpm, frac, -1 if budget_inr is None else budget_inr,
            -1 if budget_tokens is None else budget_tokens, f"{est_inr:.10f}", est_tok])
        return int(code), float(curr), float(prev), frac, float(s_inr), int(float(s_tok))

    async def settle(self, team, period, est_inr, est_tok, inr, tok):
        k_inr, k_inr_res, k_tok, k_tok_res = self._bk(team, period)
        pipe = self.r.pipeline(transaction=False)
        pipe.incrbyfloat(k_inr_res, -est_inr)
        pipe.incrby(k_tok_res, -est_tok)
        pipe.incrbyfloat(k_inr, inr)
        pipe.incrby(k_tok, tok)
        pipe.expire(k_inr, 40 * 86400)
        pipe.expire(k_tok, 40 * 86400)
        await pipe.execute()

    async def spent(self, team, period):
        k_inr, _, k_tok, _ = self._bk(team, period)
        inr, tok = await self.r.mget(k_inr, k_tok)
        return float(inr or 0), int(float(tok or 0))


class MemoryLimits:
    """Same behavior in process memory. Used by tests and while Redis is unreachable."""

    def __init__(self):
        self.rl: dict[str, int] = defaultdict(int)
        self.v: dict[str, float] = defaultdict(float)

    async def admit(self, key_id, rpm, team, period, budget_inr, budget_tokens, est_inr, est_tok, now):
        win = int(now // WINDOW_S)
        frac = (now % WINDOW_S) / WINDOW_S
        curr, prev = self.rl[f"{key_id}:{win}"], self.rl[f"{key_id}:{win - 1}"]
        b = f"{team}:{period}"
        s_inr, s_tok = self.v[b + ":inr"], int(self.v[b + ":tok"])
        r_inr, r_tok = max(0, self.v[b + ":inr_res"]), max(0, self.v[b + ":tok_res"])
        if prev * (1 - frac) + curr + 1 > rpm:
            code = RPM_EXCEEDED
        elif budget_inr is not None and s_inr + r_inr >= budget_inr:
            code = INR_EXCEEDED
        elif budget_tokens is not None and s_tok + r_tok >= budget_tokens:
            code = TOKENS_EXCEEDED
        else:
            code = OK
            curr += 1
            self.rl[f"{key_id}:{win}"] = curr
            self.v[b + ":inr_res"] += est_inr
            self.v[b + ":tok_res"] += est_tok
        return code, float(curr), float(prev), frac, s_inr, s_tok

    async def settle(self, team, period, est_inr, est_tok, inr, tok):
        b = f"{team}:{period}"
        self.v[b + ":inr_res"] -= est_inr
        self.v[b + ":tok_res"] -= est_tok
        self.v[b + ":inr"] += inr
        self.v[b + ":tok"] += tok

    async def spent(self, team, period):
        b = f"{team}:{period}"
        return self.v[b + ":inr"], int(self.v[b + ":tok"])


class Limits:
    def __init__(self, primary, backup: MemoryLimits | None = None, period: str = "month", clock=time.time):
        self.primary = primary
        self.backup = backup
        self.period = period
        self.clock = clock
        self._warned = False

    async def _call(self, name, *args):
        try:
            return await getattr(self.primary, name)(*args)
        except (RedisError, OSError, asyncio.TimeoutError) as e:
            if self.backup is None:
                raise
            if not self._warned:
                log.warning("limits: redis unavailable (%s), using per-process limits", e)
                self._warned = True
            return await getattr(self.backup, name)(*args)

    async def admit(self, key_id: str, rpm: int, team_id: str, budget_inr: float | None,
                    budget_tokens: int | None, est_inr: float, est_tokens: int) -> Decision:
        now = self.clock()
        code, curr, prev, frac, s_inr, s_tok = await self._call(
            "admit", key_id, rpm, team_id, period_id(self.period, now),
            budget_inr, budget_tokens, est_inr, est_tokens, now)
        used = prev * (1 - frac) + curr
        retry = _retry_after(rpm, curr, prev, frac) if code == RPM_EXCEEDED else 0
        return Decision(code, rpm, used, retry, s_inr, s_tok)

    async def settle(self, team_id: str, est_inr: float, est_tokens: int,
                     actual_inr: float, actual_tokens: int, at: float) -> None:
        await self._call("settle", team_id, period_id(self.period, at),
                         est_inr, est_tokens, actual_inr, actual_tokens)

    async def spent(self, team_id: str) -> tuple[float, int]:
        return await self._call("spent", team_id, period_id(self.period, self.clock()))
