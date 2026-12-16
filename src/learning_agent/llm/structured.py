"""Structured generation with validation feedback (prompt-based, model-agnostic)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from ..logging import get_logger
from .json_utils import extract_json

log = get_logger("llm.structured")

T = TypeVar("T", bound=BaseModel)


@dataclass
class StructuredResult:
    parsed: BaseModel | None
    raw: str
    errors: list[str] = field(default_factory=list)
    attempts: int = 0


def generate_structured(
    llm: Any,
    system: str,
    user: str,
    schema_cls: type[T],
    retries: int = 1,
    max_new_tokens: int | None = None,
) -> StructuredResult:
    """Ask the model for JSON matching ``schema_cls``, retrying with the error text."""
    errors: list[str] = []
    prompt = user
    raw = ""

    for attempt in range(retries + 1):
        try:
            message = llm.complete(system, prompt, max_new_tokens=max_new_tokens)
        except Exception as exc:
            log.warning("model unavailable: %s", exc)
            return StructuredResult(None, "", ["模型不可用"], attempt + 1)
        metadata = getattr(message, "response_metadata", None) or {}
        raw = metadata.get("raw", getattr(message, "content", message))
        if not isinstance(raw, str):
            raw = ""
        data = extract_json(raw)
        if data is None:
            errors.append("输出不是合法 JSON 对象")
        else:
            try:
                return StructuredResult(
                    parsed=schema_cls.model_validate(data),
                    raw=raw,
                    errors=errors,
                    attempts=attempt + 1,
                )
            except ValidationError as exc:
                for err in exc.errors()[:5]:
                    path = ".".join(str(p) for p in err["loc"])
                    errors.append(f"{path}: {err['msg']}")

        if attempt < retries:
            prompt = (
                f"{user}\n\n上一次输出不合格：{'; '.join(errors[-4:])}\n"
                "请严格只输出符合 schema 的 JSON 对象，不要输出任何其它内容。"
            )
            log.info("structured retry %d: %s", attempt + 1, errors[-2:])

    return StructuredResult(parsed=None, raw=raw, errors=errors, attempts=retries + 1)
