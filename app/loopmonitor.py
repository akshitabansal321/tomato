"""Measures how late the event loop wakes up. Anything that blocks the loop (CPU-heavy work, a
synchronous call) shows up here as lag, and every request in flight is delayed by that much."""
import asyncio
from collections import deque


class LoopLagMonitor:
    def __init__(self, interval_s: float = 0.05, window: int = 1200):
        self.interval_s = interval_s
        self.samples_ms: deque[float] = deque(maxlen=window)  # about the last minute at the default interval

    async def run(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            expected_wake_time = loop.time() + self.interval_s
            await asyncio.sleep(self.interval_s)
            self.samples_ms.append(max(0.0, (loop.time() - expected_wake_time) * 1000))

    def snapshot(self) -> dict:
        ordered = sorted(self.samples_ms)
        if not ordered:
            return {"p50_ms": None, "p95_ms": None, "p99_ms": None, "max_ms": None, "samples": 0}

        def nearest_rank(percent: int) -> float:
            return round(ordered[max(0, -(-percent * len(ordered) // 100) - 1)], 2)

        return {"p50_ms": nearest_rank(50), "p95_ms": nearest_rank(95), "p99_ms": nearest_rank(99),
                "max_ms": round(ordered[-1], 2), "samples": len(ordered)}
