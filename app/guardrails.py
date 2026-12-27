"""Guardrails: PII redaction, blocked topics, JSON-schema output validation."""
import copy
import json
import logging
import re
from collections import Counter

from jsonschema import Draft202012Validator

# ---------- PII ----------
# Digits include Devanagari (०-९) so Hindi text like "मेरा नंबर ९८७६५ ४३२१० है" is caught too
DIGIT = "[0-9\u0966-\u096F]"
_OPTIONAL_SEPARATOR = r"[\s-]?"

PII_PATTERNS: list[tuple[str, re.Pattern]] = [
    # Order matters: 12-digit Aadhaar before 10-digit phone, so a phone never eats part of one
    ("AADHAAR", re.compile(rf"(?<!{DIGIT}){DIGIT}{{4}}{_OPTIONAL_SEPARATOR}{DIGIT}{{4}}{_OPTIONAL_SEPARATOR}{DIGIT}{{4}}(?!{DIGIT})")),
    ("PAN", re.compile(r"(?<![A-Za-z0-9])[A-Za-z]{5}[0-9]{4}[A-Za-z](?![A-Za-z0-9])")),
    ("EMAIL", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")),
    # Indian mobile: optional +91 / 0091 / 0 prefix, starts with 6-9, 10 digits, optional space or dash
    ("PHONE", re.compile(rf"(?<!{DIGIT})(?:(?:\+|00)91{_OPTIONAL_SEPARATOR}|0)?[6-9\u096C-\u096F]{DIGIT}{{4}}{_OPTIONAL_SEPARATOR}{DIGIT}{{5}}(?!{DIGIT})")),
    # Other international numbers in +CC form
    ("PHONE", re.compile(r"(?<![\w+])\+[1-9]\d{0,2}[\s-]?\d(?:[\s-]?\d){6,11}(?!\d)")),
]


def redact_text(text: str, counts: Counter | None = None) -> str:
    for label, pattern in PII_PATTERNS:
        text, replacement_count = pattern.subn(f"[REDACTED_{label}]", text)
        if replacement_count and counts is not None:
            counts[label] += replacement_count
    return text


def _redact_content(content, counts: Counter):
    if isinstance(content, str):
        return redact_text(content, counts)
    if isinstance(content, list):  # multi-part content: only text parts carry PII
        return [{**part, "text": redact_text(part["text"], counts)}
                if isinstance(part, dict) and isinstance(part.get("text"), str) else part for part in content]
    return content


def redact_body(body: dict) -> tuple[dict, Counter]:
    """Copy of the request with PII masked in every message and tool-call argument."""
    counts: Counter = Counter()
    redacted_body = copy.deepcopy(body)
    for message in redacted_body.get("messages", []):
        if "content" in message:
            message["content"] = _redact_content(message["content"], counts)
        for tool_call in message.get("tool_calls") or ():
            function = tool_call.get("function") or {}
            if isinstance(function.get("arguments"), str):
                function["arguments"] = redact_text(function["arguments"], counts)
    return redacted_body, counts


class RedactingFilter(logging.Filter):
    """Safety net: masks PII in every log line, whatever logged it."""

    def filter(self, record: logging.LogRecord) -> bool:
        # Redact msg and each arg in place. Keeping args as a tuple matters: uvicorn's access
        # formatter unpacks record.args, so replacing them with () or None breaks access logs.
        if isinstance(record.msg, str):
            record.msg = redact_text(record.msg)
        if isinstance(record.args, tuple):
            record.args = tuple(redact_text(argument) if isinstance(argument, str) else argument
                                for argument in record.args)
        elif isinstance(record.args, dict):
            record.args = {name: redact_text(value) if isinstance(value, str) else value
                           for name, value in record.args.items()}
        return True


def install_log_redaction() -> None:
    redacting_filter = RedactingFilter()
    for name in ("", "uvicorn", "uvicorn.error", "uvicorn.access"):
        logger = logging.getLogger(name)
        logger.addFilter(redacting_filter)
        for handler in logger.handlers:
            handler.addFilter(redacting_filter)


# ---------- blocked topics ----------
_SUFFIXES = ("ations", "ation", "ically", "ical", "ings", "ing", "ies", "ers", "er", "es", "ed", "s", "y")


def _stem(word: str) -> str:
    for suffix in _SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]  # short plurals: tips -> tip
    return word


def _topic_pattern(topic: str) -> re.Pattern:
    """'politics' -> matches politics, political, politician. 'stock tips' -> stock tip(s)."""
    words = [_stem(word) for word in re.findall(r"\w+", topic.lower())]
    return re.compile(r"\b" + r"\w*[\s\-_]+".join(map(re.escape, words)) + r"\w*", re.IGNORECASE)


def _texts(content) -> list[str]:
    if isinstance(content, str):
        return [content]
    if isinstance(content, list):
        return [part["text"] for part in content if isinstance(part, dict) and isinstance(part.get("text"), str)]
    return []


def find_blocked_topic(body: dict, topics: tuple[str, ...]) -> str | None:
    """Returns the first blocked topic a user message mentions."""
    if not topics:
        return None
    user_text = "\n".join(text for message in body.get("messages", []) if message.get("role") == "user"
                          for text in _texts(message.get("content")))
    for topic in topics:
        if topic.strip() and _topic_pattern(topic).search(user_text):
            return topic
    return None


# ---------- JSON-schema output ----------
def output_schema(body: dict) -> dict | None:
    """Schema the response must match, from response_format. json_object means 'any object'."""
    response_format = body.get("response_format") or {}
    if response_format.get("type") == "json_schema":
        return (response_format.get("json_schema") or {}).get("schema") or {"type": "object"}
    if response_format.get("type") == "json_object":
        return {"type": "object"}
    return None


_FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL)


def parse_json(text: str | None):
    """Parses model output, tolerating ```json fences and prose around one JSON object."""
    if not text:
        raise ValueError("empty output")
    fence_match = _FENCE.match(text)
    candidate = fence_match.group(1) if fence_match else text.strip()
    try:
        return json.loads(candidate)
    except ValueError:
        start, end = candidate.find("{"), candidate.rfind("}")
        if start != -1 and end > start:
            return json.loads(candidate[start:end + 1])
        raise


def validate_output(text: str | None, schema: dict) -> tuple[object | None, list[str]]:
    """Returns (parsed, errors). Empty errors means valid."""
    try:
        data = parse_json(text)
    except ValueError as error:
        return None, [f"not valid JSON: {error}"]
    errors = [f"{'/'.join(map(str, validation_error.absolute_path)) or '$'}: {validation_error.message}"
              for validation_error in Draft202012Validator(schema).iter_errors(data)]
    return data, errors[:10]


def repair_messages(messages: list[dict], bad_output: str | None, errors: list[str], schema: dict) -> list[dict]:
    return messages + [
        {"role": "assistant", "content": bad_output or ""},
        {"role": "user", "content": (
            "Your previous reply did not match the required JSON schema.\n"
            "Errors:\n- " + "\n- ".join(errors) +
            "\n\nSchema:\n" + json.dumps(schema) +
            "\n\nReply again with only the corrected JSON. No prose, no code fences.")},
    ]
