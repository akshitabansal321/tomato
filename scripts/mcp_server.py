"""Tomato AI Gateway — MCP Server

Exposes gateway analytics as MCP tools so any MCP-compatible client
(Claude Desktop, etc.) can query the platform in natural language.

Usage:
    python -m scripts.mcp_server [--base-url URL] [--admin-token TOKEN]

Claude Desktop config (~/.config/claude/claude_desktop_config.json):
    {
      "mcpServers": {
        "tomato": {
          "command": "/path/to/tomato_ai/.venv/bin/python",
          "args": ["-m", "scripts.mcp_server",
                   "--base-url", "http://localhost:8000",
                   "--admin-token", "<your-admin-token>"]
        }
      }
    }

Available tools:
    get_top_spending_team     Which team spent the most in a time window?
    get_metrics               Overall gateway metrics (latency, errors, spend, cache)
    get_provider_health       Per-provider attempt failure rates and spend
    get_recent_traces         Recent requests, optionally filtered by team or session
    get_trace_detail          Full detail for one trace by request ID
    get_error_summary         Error breakdown for a time window
"""
import argparse
import json
import sys

import httpx
from mcp.server.mcpserver import MCPServer
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool

# ---------------------------------------------------------------------------
# Argument parsing (must happen before the server is constructed)
# ---------------------------------------------------------------------------

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--base-url", default="http://localhost:8000")
parser.add_argument("--admin-token", default=None)
options, _ = parser.parse_known_args()

GATEWAY_BASE_URL = options.base_url.rstrip("/")
ADMIN_TOKEN = options.admin_token

# ---------------------------------------------------------------------------
# Gateway HTTP helpers
# ---------------------------------------------------------------------------

def _auth_headers() -> dict:
    if ADMIN_TOKEN:
        return {"Authorization": f"Bearer {ADMIN_TOKEN}"}
    return {}


def _get(path: str, params: dict | None = None) -> dict:
    url = GATEWAY_BASE_URL + path
    with httpx.Client(timeout=15) as http_client:
        response = http_client.get(url, headers=_auth_headers(), params=params or {})
    response.raise_for_status()
    return response.json()


def _format_inr(amount: float) -> str:
    return f"₹{amount:.4f}" if amount < 1 else f"₹{amount:.2f}"


# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------

def tool_get_top_spending_team(window: str = "24h") -> str:
    """Which team spent the most in the given time window?"""
    metrics = _get("/api/metrics", {"window": window})
    teams_by_spend = sorted(metrics.get("by_team", []), key=lambda team: -team["spend_inr"])
    if not teams_by_spend:
        return f"No traffic recorded in the last {window}."

    top_team = teams_by_spend[0]
    lines = [
        f"Top spending team in the last {window}: **{top_team['team']}**",
        f"  Spend:    {_format_inr(top_team['spend_inr'])}",
        f"  Requests: {top_team['requests']}",
        f"  Tokens:   {top_team['tokens']:,}",
        f"  Error rate: {top_team['error_rate'] * 100:.1f}%",
        f"  p95 latency: {top_team.get('p95_ms') or '–'} ms",
        "",
        "All teams ranked by spend:",
    ]
    for rank, team in enumerate(teams_by_spend, 1):
        lines.append(
            f"  {rank}. {team['team']:<30} {_format_inr(team['spend_inr']):>10}  "
            f"{team['requests']} requests"
        )
    return "\n".join(lines)


def tool_get_metrics(window: str = "1h") -> str:
    """Overall gateway metrics: latency, error rate, spend, cache hit rate, fallback rate."""
    metrics = _get("/api/metrics", {"window": window})
    latency = metrics.get("latency", {})
    overhead = metrics.get("gateway_overhead", {})
    ttft = metrics.get("ttft", {})
    pipeline = metrics.get("pipeline", {})

    lines = [
        f"Gateway metrics — last {window}  (since {metrics.get('since', '?')[:19]})",
        "",
        f"  Requests:       {metrics['requests']}",
        f"  Tokens:         {metrics['tokens']:,}",
        f"  Spend:          {_format_inr(metrics['spend_inr'])}",
        f"  Error rate:     {metrics['error_rate'] * 100:.2f}%",
        f"  Rejected (4xx): {metrics['rejected_rate'] * 100:.2f}%",
        f"  Cache hit rate: {metrics['cache_hit_rate'] * 100:.1f}%",
        f"  Fallback rate:  {metrics['fallback_rate'] * 100:.1f}%",
        "",
        f"  Latency p50:    {latency.get('p50_ms') or '–'} ms",
        f"  Latency p95:    {latency.get('p95_ms') or '–'} ms",
        f"  TTFT p50:       {ttft.get('p50_ms') or '–'} ms",
        f"  TTFT p95:       {ttft.get('p95_ms') or '–'} ms",
        f"  Overhead p50:   {overhead.get('p50_ms') or '–'} ms",
        f"  Overhead p95:   {overhead.get('p95_ms') or '–'} ms",
        "",
        f"  Trace queue lag:  {pipeline.get('queue_lag', '?')}",
        f"  Dropped traces:   {pipeline.get('dropped', 0)}",
    ]
    return "\n".join(lines)


def tool_get_provider_health(window: str = "1h") -> str:
    """Per-provider attempt failure rates, requests served and spend."""
    metrics = _get("/api/metrics", {"window": window})
    providers = metrics.get("by_provider", [])
    if not providers:
        return f"No provider traffic recorded in the last {window}."

    lines = [f"Provider health — last {window}:", ""]
    for provider in providers:
        failure_rate = provider.get("attempt_failure_rate", 0)
        health_indicator = "✅" if failure_rate < 0.05 else ("⚠️" if failure_rate < 0.20 else "❌")
        lines.append(
            f"  {health_indicator} {provider['provider']:<12} "
            f"served {provider['served']:>5}  "
            f"attempts {provider['attempts']:>5}  "
            f"failure rate {failure_rate * 100:>5.1f}%  "
            f"spend {_format_inr(provider['spend_inr']):>10}  "
            f"p95 {provider.get('p95_ms') or '–'} ms"
        )
    return "\n".join(lines)


def tool_get_recent_traces(limit: int = 20, team: str | None = None,
                           session: str | None = None, errors_only: bool = False) -> str:
    """Recent gateway requests. Filter by team name, agent session, or errors only."""
    params: dict = {"limit": min(limit, 100)}
    if team:
        params["team"] = team
    if session:
        params["session"] = session
    if errors_only:
        params["errors_only"] = "true"

    data = _get("/api/traces", params)
    traces = data.get("data", [])
    if not traces:
        return "No traces found matching the filters."

    lines = [f"Recent traces ({len(traces)} shown):", ""]
    for trace in traces:
        status = trace["status"]
        status_icon = "✅" if status == 200 and not trace.get("error_code") else ("⚠️" if status < 500 else "❌")
        route = f"{trace.get('provider') or '–'}/{trace.get('model') or '–'}"
        flags = [
            flag for flag, active in [
                ("stream", trace.get("stream")),
                ("fallback", trace.get("fallback")),
                ("cache", trace.get("cache_hit")),
                ("agent", bool(trace.get("agent_session"))),
            ] if active
        ]
        lines.append(
            f"  {status_icon} {trace['ts'][:19]}  {trace['team_name']:<20}  "
            f"{status}  {route:<35}  "
            f"{trace.get('total_tokens', 0):>5} tok  "
            f"{_format_inr(trace.get('cost_inr', 0)):>10}  "
            f"{trace.get('latency_ms', 0):.0f} ms"
            + (f"  [{', '.join(flags)}]" if flags else "")
        )
        if trace.get("error_code"):
            lines.append(f"       error: {trace['error_code']}")
    return "\n".join(lines)


def tool_get_trace_detail(trace_id: str) -> str:
    """Full detail for a single trace by its request ID."""
    trace = _get(f"/api/traces/{trace_id}")
    lines = [
        f"Trace: {trace['id']}",
        f"  Time:     {trace['ts'][:19]}",
        f"  Team:     {trace['team_name']} ({trace['team_id']})",
        f"  Status:   {trace['status']}" + (f"  error: {trace['error_code']}" if trace.get("error_code") else ""),
        f"  Route:    {trace.get('requested_model') or '?'} → {trace.get('provider') or '–'}/{trace.get('model') or '–'}",
        f"  Policy:   {trace.get('policy')}",
        f"  Tokens:   {trace.get('prompt_tokens')} prompt + {trace.get('completion_tokens')} completion = {trace.get('total_tokens')}",
        f"  Cost:     {_format_inr(trace.get('cost_inr', 0))}  (source: {trace.get('usage_source') or '–'})",
        f"  Latency:  {trace.get('latency_ms')} ms total  |  upstream {trace.get('upstream_ms')} ms  |  overhead {trace.get('overhead_ms')} ms",
    ]
    if trace.get("ttft_ms"):
        lines.append(f"  TTFT:     {trace['ttft_ms']} ms")
    flags = [flag for flag, active in [
        ("stream", trace.get("stream")), ("fallback", trace.get("fallback")),
        ("cache_hit", trace.get("cache_hit")), ("schema: " + (trace.get("schema_state") or ""), trace.get("schema_state")),
    ] if active]
    if flags:
        lines.append(f"  Flags:    {', '.join(flags)}")
    if trace.get("prompt_name"):
        lines.append(f"  Prompt:   {trace['prompt_name']}@{trace.get('prompt_version')}")
    if trace.get("agent_session"):
        lines.append(f"  Session:  {trace['agent_session']}")
    if trace.get("pii"):
        lines.append(f"  PII redacted: {trace['pii']}")
    if trace.get("attempts"):
        lines.append(f"  Attempts ({len(trace['attempts'])}):")
        for attempt in trace["attempts"]:
            ok_indicator = "✅" if attempt.get("ok") else "❌"
            lines.append(
                f"    {ok_indicator} {attempt.get('provider')}/{attempt.get('model')}  "
                f"{attempt.get('ms', 0):.0f} ms"
                + (f"  [{attempt.get('note')}]" if attempt.get("note") else "")
            )
    if trace.get("request_preview"):
        lines.append(f"  Request:  {trace['request_preview'][:200]}")
    if trace.get("response_preview"):
        lines.append(f"  Response: {trace['response_preview'][:200]}")
    return "\n".join(lines)


def tool_get_error_summary(window: str = "1h") -> str:
    """Breakdown of errors and rejections in a time window."""
    metrics = _get("/api/metrics", {"window": window})
    total_requests = metrics["requests"]
    if total_requests == 0:
        return f"No requests in the last {window}."

    error_traces = _get("/api/traces", {"limit": 100, "errors_only": "true"})
    error_counts: dict[str, int] = {}
    for trace in error_traces.get("data", []):
        code = trace.get("error_code") or f"http_{trace['status']}"
        error_counts[code] = error_counts.get(code, 0) + 1

    lines = [
        f"Error summary — last {window}:",
        f"  Total requests: {total_requests}",
        f"  Error rate:     {metrics['error_rate'] * 100:.2f}%  ({int(metrics['error_rate'] * total_requests)} errors)",
        f"  Rejected (4xx): {metrics['rejected_rate'] * 100:.2f}%  ({int(metrics['rejected_rate'] * total_requests)} rejected)",
        "",
    ]
    if error_counts:
        lines.append("  Error codes (recent 100 errors):")
        for error_code, count in sorted(error_counts.items(), key=lambda item: -item[1]):
            lines.append(f"    {error_code:<35} {count}")
    else:
        lines.append("  No errors in recent traces.")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# MCP server definition
# ---------------------------------------------------------------------------

TOOLS = [
    Tool(
        name="get_top_spending_team",
        description="Find which team spent the most on LLM calls. Answers questions like 'which team spent the most yesterday?' or 'who is using the most tokens this week?'",
        inputSchema={
            "type": "object",
            "properties": {
                "window": {
                    "type": "string",
                    "enum": ["15m", "1h", "24h", "7d"],
                    "default": "24h",
                    "description": "Time window to look back. Use '24h' for 'yesterday'.",
                },
            },
        },
    ),
    Tool(
        name="get_metrics",
        description="Get overall gateway metrics: request count, latency (p50/p95), error rate, spend, cache hit rate, fallback rate, and gateway overhead.",
        inputSchema={
            "type": "object",
            "properties": {
                "window": {
                    "type": "string",
                    "enum": ["15m", "1h", "24h", "7d"],
                    "default": "1h",
                },
            },
        },
    ),
    Tool(
        name="get_provider_health",
        description="Check the health of each LLM provider: how many requests they served, attempt failure rates, and spend.",
        inputSchema={
            "type": "object",
            "properties": {
                "window": {
                    "type": "string",
                    "enum": ["15m", "1h", "24h", "7d"],
                    "default": "1h",
                },
            },
        },
    ),
    Tool(
        name="get_recent_traces",
        description="List recent gateway requests with status, route, tokens, cost and latency. Can filter by team, agent session, or errors only.",
        inputSchema={
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "default": 20, "minimum": 1, "maximum": 100},
                "team": {"type": "string", "description": "Filter by team name."},
                "session": {"type": "string", "description": "Filter by agent session ID prefix."},
                "errors_only": {"type": "boolean", "default": False},
            },
        },
    ),
    Tool(
        name="get_trace_detail",
        description="Get full detail for a single request trace: route, attempts, tokens, cost, latency, PII counts, request and response previews.",
        inputSchema={
            "type": "object",
            "properties": {
                "trace_id": {"type": "string", "description": "The request ID from a trace listing."},
            },
            "required": ["trace_id"],
        },
    ),
    Tool(
        name="get_error_summary",
        description="Get a breakdown of errors and rejections: error rate, rejection rate, and counts by error code.",
        inputSchema={
            "type": "object",
            "properties": {
                "window": {
                    "type": "string",
                    "enum": ["15m", "1h", "24h", "7d"],
                    "default": "1h",
                },
            },
        },
    ),
]

TOOL_HANDLERS = {
    "get_top_spending_team": lambda args: tool_get_top_spending_team(args.get("window", "24h")),
    "get_metrics": lambda args: tool_get_metrics(args.get("window", "1h")),
    "get_provider_health": lambda args: tool_get_provider_health(args.get("window", "1h")),
    "get_recent_traces": lambda args: tool_get_recent_traces(
        limit=args.get("limit", 20),
        team=args.get("team"),
        session=args.get("session"),
        errors_only=args.get("errors_only", False),
    ),
    "get_trace_detail": lambda args: tool_get_trace_detail(args["trace_id"]),
    "get_error_summary": lambda args: tool_get_error_summary(args.get("window", "1h")),
}


async def run_server() -> None:
    server = MCPServer("tomato-gateway")

    @server.list_tools()
    async def list_tools():
        return TOOLS

    @server.call_tool()
    async def call_tool(name: str, arguments: dict):
        handler = TOOL_HANDLERS.get(name)
        if handler is None:
            return [TextContent(type="text", text=f"Unknown tool: {name}")]
        try:
            result_text = handler(arguments or {})
        except httpx.HTTPStatusError as error:
            result_text = f"Gateway returned HTTP {error.response.status_code}: {error.response.text[:300]}"
        except httpx.ConnectError:
            result_text = f"Could not connect to gateway at {GATEWAY_BASE_URL}. Is the server running?"
        except Exception as error:
            result_text = f"Error: {type(error).__name__}: {error}"
        return [TextContent(type="text", text=result_text)]

    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


if __name__ == "__main__":
    import asyncio
    asyncio.run(run_server())
