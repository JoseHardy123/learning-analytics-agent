"""Evidence-reference collection and checking.

The LLM may only cite fields that actually exist in the tool results; this is
what stops a confident-sounding but fabricated justification from being stored.
"""

from __future__ import annotations

from typing import Any


def flatten_refs(payload: Any, prefix: str, max_depth: int = 5) -> list[str]:
    """Collect dotted paths for every leaf (dict key / list value) in ``payload``."""
    out: list[str] = []

    def walk(value: Any, path: str, depth: int) -> None:
        if depth > max_depth:
            return
        if isinstance(value, dict):
            if not value:
                out.append(path)
                return
            for key, child in value.items():
                walk(child, f"{path}.{key}", depth + 1)
        elif isinstance(value, list):
            if all(not isinstance(v, (dict, list)) for v in value):
                out.append(path)
            else:
                for idx, child in enumerate(value[:5]):
                    walk(child, f"{path}[{idx}]", depth + 1)
        else:
            out.append(path)

    walk(payload, prefix, 0)
    return out


class EvidenceChecker:
    def __init__(self, allowed: list[str]):
        self.allowed = set(allowed)

    def check(self, refs: list[str]) -> list[str]:
        """Return refs that are not backed by any tool result (should be empty)."""
        unknown = []
        for ref in refs:
            if ref in self.allowed:
                continue
            if self._fuzzy(ref):
                continue
            unknown.append(ref)
        return unknown

    def _fuzzy(self, ref: str) -> bool:
        """Permit aggregate branches only, never fabricated array indices."""
        if ref.count(".") < 2 or "[" in ref:
            return False
        prefix = f"{ref}."
        return any(candidate.startswith(prefix) for candidate in self.allowed)


def collect_allowed_refs(payloads: dict[str, Any]) -> list[str]:
    """``payloads`` maps prefix -> tool payload dict."""
    refs: list[str] = []
    for prefix, payload in payloads.items():
        if payload is None:
            continue
        refs.extend(flatten_refs(payload, prefix))
    return sorted(set(refs))
