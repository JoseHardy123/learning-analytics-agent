"""Conditional routing for the learning-agent graph."""

from __future__ import annotations

from .state import AgentState


def route_entry(state: AgentState) -> str:
    task = state.get("task_type") or "state_analysis"
    if task in ("state_analysis", "daily_report", "open_question"):
        return task
    return "state_analysis"


def route_after_prepare(state: AgentState) -> str:
    """Absence is decided by rules, skip tools + LLM entirely."""
    if state.get("validation_status") == "no_data":
        return "empty"
    if state.get("validation_status") == "deterministic":
        return "skip"
    return "tools"


def route_after_validate(state: AgentState) -> str:
    status = state.get("validation_status")
    if status == "retry":
        return "retry"
    if status == "fallback":
        return "fallback"
    return "persist"


def route_after_collect(state: AgentState) -> str:
    return "error" if not state.get("report_stats") else "generate"


def route_after_report_validate(state: AgentState) -> str:
    status = state.get("validation_status")
    if status == "retry":
        return "retry"
    if status == "fallback":
        return "fallback"
    return "persist"
