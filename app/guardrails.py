"""Guardrails: PII redaction, blocked topics, JSON-schema output validation."""
import copy
import json
import logging
import re
from collections import Counter

from jsonschema import Draft202012Validator

# ---------- PII ----------
# Digits include Devanagari (०-९) so Hindi text like "मेरा नंबर ९८७६५ ४३२१० है" is caught too
D = "[0-9\u0966-\u096F]"
_SEP = r"[\s-]?"

PII_PATTERNS: list[tuple[str, re.Pattern]] = [
    # Order matters: 12-digit Aadhaar before 10-digit phone, so a phone never eats part of one
    ("AADHAAR", re.compile(rf"(?<!{D}){D}{{4}}{_SEP}{D}{{4}}{_SEP}{D}{{4}}(?!{D})")),
    ("PAN", re.compile(r"(?<![A-Za-z0-9])[A-Za-z]{5}[0-9]{4}[A-Za-z](?![A-Za-z0-9])")),
    ("EMAIL", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")),
    # Indian mobile: optional +91 / 0091 / 0 prefix, starts with 6-9, 10 digits, optional space or dash
    ("PHONE", re.compile(rf"(?<!{D})(?:(?:\+|00)91{_SEP}|0)?[6-9\u096C-\u096F]{D}{{4}}{_SEP}{D}{{5}}(?!{D})")),
    # Other international numbers in +CC form
    ("PHONE", re.compile(r"(?<![\w+])\+[1-9]\d{0,2}[\s-]?\d(?:[\s-]?\d){6,11}(?!\d)")),
]


def redact_text(text: str, counts: Counter | None = None) -> str:
    for label, pat in PII_PATTERNS:
        text, n = pat.subn(f"[REDACTED_{label}]", text)
        if n and counts is not None:
            counts[label] += n
    return text


def _redact_content(content, counts: Counter):
    if isinstance(content, str):
        return redact_text(content, counts)
    if isinstance(content, list):  # multi-part content: only text parts carry PII
        return [{**p, "text": redact_text(p["text"], counts)}
                if isinstance(p, dict) and isinstance(p.get("text"), str) else p for p in content]
    return content


def redact_body(body: dict) -> tuple[dict, Counter]:
    """Copy of the request with PII masked in every message and tool-call argument."""
    counts: Counter = Counter()
    out = copy.deepcopy(body)
    for m in out.get("messages", []):
        if "content" in m:
            m["content"] = _redact_content(m["content"], counts)
        for tc in m.get("tool_calls") or ():
            fn = tc.get("function") or {}
            if isinstance(fn.get("arguments"), str):
                fn["arguments"] = redact_text(fn["arguments"], counts)
    return out, counts


class RedactingFilter(logging.Filter):
    """Safety net: masks PII in every log line, whatever logged it."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
        except Exception:
            return True
        record.msg, record.args = redact_text(msg), None
        return True


def install_log_redaction() -> None:
    f = RedactingFilter()
    for name in ("", "uvicorn", "uvicorn.error", "uvicorn.access"):
        for h in logging.getLogger(name).handlers:
            h.addFilter(f)


# ---------- blocked topics ----------
_SUFFIXES = ("ations", "ation", "ically", "ical", "ings", "ing", "ies", "ers", "er", "es", "ed", "s", "y")


def _stem(word: str) -> str:
    for suf in _SUFFIXES:
        if word.endswith(suf) and len(word) - len(suf) >= 4:
            return word[: -len(suf)]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]  # short plurals: tips -> tip
    return word


def _topic_pattern(topic: str) -> re.Pattern:
    """'politics' -> matches politics, political, politician. 'stock tips' -> stock tip(s)."""
    words = [_stem(w) for w in re.findall(r"\w+", topic.lower())]
    return re.compile(r"\b" + r"\w*[\s\-_]+".join(map(re.escape, words)) + r"\w*", re.IGNORECASE)


def _texts(content) -> list[str]:
    if isinstance(content, str):
        return [content]
    if isinstance(content, list):
        return [p["text"] for p in content if isinstance(p, dict) and isinstance(p.get("text"), str)]
    return []


def find_blocked_topic(body: dict, topics: tuple[str, ...]) -> str | None:
    """Returns the first blocked topic a user message mentions."""
    if not topics:
        return None
    user_text = "\n".join(t for m in body.get("messages", []) if m.get("role") == "user"
                          for t in _texts(m.get("content")))
    for topic in topics:
        if topic.strip() and _topic_pattern(topic).search(user_text):
            return topic
    return None


# ---------- JSON-schema output ----------
def output_schema(body: dict) -> dict | None:
    """Schema the response must match, from response_format. json_object means 'any object'."""
    rf = body.get("response_format") or {}
    if rf.get("type") == "json_schema":
        return (rf.get("json_schema") or {}).get("schema") or {"type": "object"}
    if rf.get("type") == "json_object":
        return {"type": "object"}
    return None


_FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL)


def parse_json(text: str | None):
    """Parses model output, tolerating ```json fences and prose around one JSON object."""
    if not text:
        raise ValueError("empty output")
    m = _FENCE.match(text)
    candidate = m.group(1) if m else text.strip()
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
    except ValueError as e:
        return None, [f"not valid JSON: {e}"]
    errors = [f"{'/'.join(map(str, e.absolute_path)) or '$'}: {e.message}"
              for e in Draft202012Validator(schema).iter_errors(data)]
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
