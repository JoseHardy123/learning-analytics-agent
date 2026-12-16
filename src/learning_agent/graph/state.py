"""Shared LangGraph state."""

from __future__ import annotations

from typing import Any, TypedDict


class AgentState(TypedDict, total=False):
    # routing
    started_at: float
    persist_result: bool
    first_raw: str
    task_type: str  # state_analysis | daily_report | open_question
    trigger_type: str  # event | periodic | manual
    student_id: str
    user_message: str

    # time window
    window_start: str
    window_end: str
    report_date: str

    # tool outputs (structured, never raw text for reasoning)
    visual: dict[str, Any] | None
    statistics: dict[str, Any] | None
    history: dict[str, Any] | None
    similar_events: list[dict[str, Any]]

    # tool bookkeeping
    query_range: dict[str, str]
    tool_calls: list[dict[str, Any]]
    allowed_refs: list[str]
    tool_plan: dict[str, Any]

    # LLM output & validation
    raw_output: str
    analysis: dict[str, Any] | None
    validation_status: str  # passed | retry | fallback | deterministic
    validation_errors: list[str]
    retry_count: int

    # answers / reports
    final_answer: str
    report_payload: dict[str, Any] | None
    report_md: str
    report_revision: tuple[int, ...]
    report_stats: dict[str, Any] | None

    error: str | None
