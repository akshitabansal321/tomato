"""Load test: many concurrent streams through the gateway, measuring the gateway's own overhead.

Usage:
  python -m scripts.load_test [--base-url URL] [--concurrency 50] [--requests-per-worker 6]
                              [--keys 1] [--mode stream|nonstream] [--provider-delay-ms 200]

Run the gateway against mock providers with a known delay so provider time can be subtracted:
  MOCK_ENABLED=true GROQ_API_KEY= GEMINI_API_KEY= MOCK_LATENCY_MS=200 MOCK_CHUNK_DELAY_MS=20 \
  SEMANTIC_CACHE_ENABLED=false uvicorn app.main:app --port 8003

Overhead = what the client measured minus the provider delay it was told about.
  ttfb overhead     time to the first streamed chunk, minus the provider's first-chunk delay
  total overhead    whole-request time minus the ideal time (first-chunk delay + chunks x chunk delay)
The server's own measurement (GET /api/metrics, gateway_overhead) is printed next to it.
--keys N uses N different API keys: with N = concurrency every request starts with a cold key lookup.
"""
import argparse
import asyncio
import json
import time

import httpx

from app.loopmonitor import LoopLagMonitor


def percentile(sorted_values: list[float], percent: float) -> float | None:
    if not sorted_values:
        return None
    rank = max(0, -(-int(percent * len(sorted_values)) // 100) - 1)
    return sorted_values[min(rank, len(sorted_values) - 1)]


def describe(name: str, values: list[float]) -> str:
    ordered = sorted(values)
    if not ordered:
        return f"{name:28} no data"
    return (f"{name:28} p50 {percentile(ordered, 50):8.1f}  p95 {percentile(ordered, 95):8.1f}  "
            f"p99 {percentile(ordered, 99):8.1f}  max {ordered[-1]:8.1f}  (ms)")


async def one_request(http_client, headers, stream: bool, results: dict, provider_delay_ms: float, chunk_delay_ms: float):
    body = {"model": "auto", "stream": stream, "messages": [{"role": "user", "content": "Load test request"}]}
    started = time.perf_counter()
    try:
        if stream:
            async with http_client.stream("POST", "/v1/chat/completions", headers=headers, json=body) as response:
                if response.status_code != 200:
                    await response.aread()
                    results["status_codes"].append(response.status_code)
                    return
                headers_at = time.perf_counter()
                first_chunk_at, chunk_count = None, 0
                async for line in response.aiter_lines():
                    if line.startswith("data: {"):
                        chunk_count += 1
                        if first_chunk_at is None:
                            first_chunk_at = time.perf_counter()
                finished = time.perf_counter()
            results["status_codes"].append(200)
            results["ttfb_overhead"].append((first_chunk_at - started) * 1000 - provider_delay_ms)
            results["headers_ms"].append((headers_at - started) * 1000)
            ideal_ms = provider_delay_ms + chunk_count * chunk_delay_ms
            results["total_overhead"].append((finished - started) * 1000 - ideal_ms)
        else:
            response = await http_client.post("/v1/chat/completions", headers=headers, json=body)
            results["status_codes"].append(response.status_code)
            if response.status_code == 200:
                results["total_overhead"].append((time.perf_counter() - started) * 1000 - provider_delay_ms)
    except Exception as error:
        results["status_codes"].append(f"exception:{type(error).__name__}")


def new_results() -> dict:
    return {"status_codes": [], "ttfb_overhead": [], "total_overhead": [], "headers_ms": []}


async def worker(http_client, headers, requests: int, stream: bool, cold_results: dict, warm_results: dict,
                 provider_delay_ms, chunk_delay_ms):
    """The first request of each worker is 'cold' (empty key cache, new connections); the rest are steady state."""
    for request_number in range(requests):
        results = cold_results if request_number == 0 else warm_results
        await one_request(http_client, headers, stream, results, provider_delay_ms, chunk_delay_ms)


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://localhost:8003")
    parser.add_argument("--concurrency", type=int, default=50)
    parser.add_argument("--requests-per-worker", type=int, default=6)
    parser.add_argument("--keys", type=int, default=1, help="number of distinct API keys (1 = one shared key)")
    parser.add_argument("--mode", choices=("stream", "nonstream"), default="stream")
    parser.add_argument("--provider-delay-ms", type=float, default=200, help="first-chunk delay of the mock provider")
    parser.add_argument("--chunk-delay-ms", type=float, default=20, help="delay between chunks of the mock provider")
    parser.add_argument("--admin-token", default=None)
    options = parser.parse_args()

    limits = httpx.Limits(max_connections=options.concurrency + 10, max_keepalive_connections=options.concurrency + 10)
    async with httpx.AsyncClient(base_url=options.base_url, timeout=120, limits=limits) as http_client:
        key_headers = []
        for _ in range(options.keys):
            api_key = (await http_client.post("/api/eval/team", json={"rpm": 1_000_000})).json()["api_key"]
            key_headers.append({"Authorization": f"Bearer {api_key}", "X-Tomato-Cache": "off"})
        stream = options.mode == "stream"
        cold_results, results = new_results(), new_results()
        total_requests = options.concurrency * options.requests_per_worker
        print(f"{options.concurrency} concurrent {options.mode} workers x {options.requests_per_worker} requests, "
              f"{options.keys} key(s), provider delay {options.provider_delay_ms:g} ms "
              f"+ {options.chunk_delay_ms:g} ms/chunk")

        client_monitor = LoopLagMonitor()
        client_monitor_task = asyncio.create_task(client_monitor.run())
        started = time.perf_counter()
        await asyncio.gather(*(
            worker(http_client, key_headers[index % len(key_headers)], options.requests_per_worker, stream,
                   cold_results, results, options.provider_delay_ms, options.chunk_delay_ms)
            for index in range(options.concurrency)))
        elapsed = time.perf_counter() - started
        client_monitor_task.cancel()

        status_counts = {}
        for status in results["status_codes"] + cold_results["status_codes"]:
            status_counts[status] = status_counts.get(status, 0) + 1
        print(f"\n{total_requests} requests in {elapsed:.1f}s = {total_requests / elapsed:.1f} req/s   status codes: {status_counts}")
        for label, group in (("cold  (1st request/worker)", cold_results), ("steady (the rest)", results)):
            if stream:
                print(describe(f"{label} ttfb", group["ttfb_overhead"]))
            print(describe(f"{label} total", group["total_overhead"]))

        print(f"load generator's own event loop lag: {client_monitor.snapshot()}  "
              f"(if this is large, the measurement is limited by the generator, not the gateway)")
        await asyncio.sleep(3)  # traces are written in the background
        params = {"window": "15m", **({"token": options.admin_token} if options.admin_token else {})}
        metrics = (await http_client.get("/api/metrics", params=params)).json()
        if "gateway_overhead" in metrics:
            overhead = metrics["gateway_overhead"]
            print(f"server: gateway_overhead     p50 {overhead['p50_ms']}  p95 {overhead['p95_ms']} (ms)   "
                  f"queue lag {metrics['pipeline']['queue_lag']}  dropped traces {metrics['pipeline']['dropped']}")
            print(f"server: event loop lag       {metrics['pipeline']['event_loop_lag']}")
        every_ttfb = results["ttfb_overhead"] + cold_results["ttfb_overhead"]
        print(json.dumps({"steady_p95_ttfb_overhead_ms": percentile(sorted(results["ttfb_overhead"]), 95),
                          "all_p95_ttfb_overhead_ms": percentile(sorted(every_ttfb), 95),
                          "errors": sum(1 for status in status_counts if status != 200)}))


asyncio.run(main())
