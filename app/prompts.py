"""Prompt templates: {{variable}} rendering and live-version resolution."""
import json
import re
import time
from dataclasses import dataclass

from sqlalchemy import select

from app.db import SessionLocal
from app.models import Prompt, PromptVersion

VARIABLE_PATTERN = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")
PROMPT_NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9._-]{0,119}$")
ALLOWED_PARAMETERS = {"temperature", "top_p", "max_tokens", "max_completion_tokens", "response_format",
                      "tools", "tool_choice", "stop", "seed", "reasoning_effort"}


class PromptError(ValueError):
    pass


@dataclass(frozen=True)
class ResolvedPrompt:
    name: str
    version: int
    messages: list
    variables: list
    model: str | None
    parameters: dict


def extract_variables(messages: list[dict]) -> list[str]:
    names: list[str] = []
    for message in messages:
        content = message.get("content")
        for variable_name in VARIABLE_PATTERN.findall(content if isinstance(content, str) else ""):
            if variable_name not in names:
                names.append(variable_name)
    return names


def render_messages(messages: list[dict], variables: dict) -> list[dict]:
    """Fills {{name}} placeholders. Every placeholder must have a value; extra values are ignored."""
    missing = [name for name in extract_variables(messages) if name not in variables]
    if missing:
        raise PromptError(f"Missing prompt variables: {', '.join(missing)}")

    def substitute(match: re.Match) -> str:
        value = variables[match.group(1)]
        return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)

    rendered = []
    for message in messages:
        content = message.get("content")
        rendered.append({**message, "content": VARIABLE_PATTERN.sub(substitute, content)}
                        if isinstance(content, str) else dict(message))
    return rendered


def validate_template(messages, parameters) -> None:
    if not isinstance(messages, list) or not messages:
        raise PromptError("'messages' must be a non-empty array.")
    for message in messages:
        if not isinstance(message, dict) or message.get("role") not in ("system", "user", "assistant"):
            raise PromptError("Each template message needs a role of system, user or assistant.")
        if not isinstance(message.get("content"), str):
            raise PromptError("Template message content must be a string.")
    unknown = set(parameters or {}) - ALLOWED_PARAMETERS
    if unknown:
        raise PromptError(f"Unsupported parameters: {', '.join(sorted(unknown))}")


def parse_prompt_reference(body: dict) -> tuple[str, int | None, dict] | None:
    """Reads the prompt reference from a chat request. Accepts
    {"prompt": {"name": "x", "version": 2, "variables": {...}}} (also "id" instead of "name"), or
    {"prompt": "x", "prompt_variables": {...}}."""
    reference = body.get("prompt")
    if reference is None:
        return None
    if isinstance(reference, str):
        name, version, variables = reference, body.get("prompt_version"), body.get("prompt_variables") or {}
    elif isinstance(reference, dict):
        name = reference.get("name") or reference.get("id")
        version, variables = reference.get("version"), reference.get("variables") or {}
    else:
        raise PromptError("'prompt' must be a name or an object.")
    if not isinstance(name, str) or not name:
        raise PromptError("'prompt' needs a name.")
    if version is not None and not isinstance(version, int):
        raise PromptError("'prompt.version' must be an integer.")
    if not isinstance(variables, dict):
        raise PromptError("Prompt variables must be an object.")
    return name, version, variables


def apply_prompt(body: dict, prompt: ResolvedPrompt, variables: dict) -> dict:
    """Request body with the rendered template in front of any caller messages.
    Request fields win over the version's parameters; the version's model is used for 'auto'."""
    applied = {field: value for field, value in body.items()
               if field not in ("prompt", "prompt_variables", "prompt_version")}
    applied["messages"] = render_messages(prompt.messages, variables) + list(body.get("messages") or [])
    if prompt.model and applied.get("model") in (None, "", "auto"):
        applied["model"] = prompt.model
    for parameter_name, value in prompt.parameters.items():
        applied.setdefault(parameter_name, value)
    return applied


class PromptCache:
    """Keeps live-version lookups off the database. A promotion clears this process's cache
    right away; other instances pick it up within `ttl_s`."""

    def __init__(self, ttl_s: float = 5.0):
        self.ttl_s = ttl_s
        self._entries: dict[tuple, tuple[float, ResolvedPrompt | None]] = {}

    def invalidate(self, team_id: str, name: str) -> None:
        for cache_key in [cache_key for cache_key in self._entries if cache_key[:2] == (team_id, name)]:
            self._entries.pop(cache_key, None)

    async def resolve(self, team_id: str, name: str, version: int | None) -> ResolvedPrompt | None:
        cache_key = (team_id, name, version)
        now = time.monotonic()
        cached_entry = self._entries.get(cache_key)
        if cached_entry and cached_entry[0] > now:
            return cached_entry[1]
        resolved = await load_prompt(team_id, name, version)
        self._entries[cache_key] = (now + self.ttl_s, resolved)
        return resolved


async def load_prompt(team_id: str, name: str, version: int | None) -> ResolvedPrompt | None:
    async with SessionLocal() as session:
        prompt = await session.scalar(select(Prompt).where(Prompt.team_id == team_id, Prompt.name == name))
        if prompt is None:
            return None
        wanted_version = version if version is not None else prompt.live_version
        if wanted_version is None:
            return None
        prompt_version = await session.scalar(select(PromptVersion).where(
            PromptVersion.prompt_id == prompt.id, PromptVersion.version == wanted_version))
    if prompt_version is None:
        return None
    return ResolvedPrompt(name=name, version=prompt_version.version, messages=prompt_version.messages,
                          variables=prompt_version.variables, model=prompt_version.model,
                          parameters=prompt_version.parameters or {})
