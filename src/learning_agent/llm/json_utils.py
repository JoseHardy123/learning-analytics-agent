"""Robust JSON extraction for small-model output."""

from __future__ import annotations

import json
import re
from typing import Any

try:  # optional but installed via requirements
    import json_repair
except Exception:  # pragma: no cover
    json_repair = None

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def _strip_noise(text: str) -> str:
    text = text.replace("<|im_end|>", "").replace("<|endoftext|>", "")
    match = _FENCE.search(text)
    if match:
        text = match.group(1)
    return text.strip()


def extract_json(text: str) -> dict[str, Any] | None:
    """Best-effort parse of a single JSON object from model output."""
    if not text:
        return None
    cleaned = _strip_noise(text)

    for candidate in _candidates(cleaned):
        try:
            value = json.loads(candidate)
            if isinstance(value, dict):
                return value
        except Exception:
            pass
        if json_repair is not None:
            try:
                value = json_repair.loads(candidate)
                if isinstance(value, dict):
                    return value
            except Exception:
                pass
    return None


def _candidates(text: str):
    yield text
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        yield text[start : end + 1]


def parse_tool_calls(text: str) -> tuple[list[dict[str, Any]], str]:
    """Split Qwen ``<tool_call>`` blocks out of a response.

    Returns ``(tool_calls, content_without_tool_blocks)``.
    """
    calls: list[dict[str, Any]] = []
    pattern = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
    for idx, match in enumerate(pattern.finditer(text)):
        payload = extract_json(match.group(1))
        if not payload:
            continue
        name = payload.get("name") or payload.get("function", {}).get("name")
        args = payload.get("arguments", payload.get("parameters", {}))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                args = {}
        if name:
            calls.append({"name": name, "args": args or {}, "id": f"call_{idx}", "type": "tool_call"})
    content = pattern.sub("", text).strip()
    return calls, content