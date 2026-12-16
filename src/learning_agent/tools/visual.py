"""Visual evidence tool: exposes observations only, never conclusions."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from ..config import AppConfig
from ..memory.dao import LearningDAO
from ..schemas import ToolResult
from ..utils import parse_dt
from ..validation.evidence_checker import flatten_refs
from ..logging import get_logger

log = get_logger("tools.visual")


class VisualTool:
    def __init__(self, dao: LearningDAO, config: AppConfig):
        self.dao = dao
        self.cfg = config

    def run(
        self,
        student_id: str,
        start: str | datetime | None = None,
        end: str | datetime | None = None,
        max_windows: int = 6,
        context_minutes: int = 60,
    ) -> ToolResult:
        start_dt = parse_dt(start) if start else None
        end_dt = parse_dt(end) if end else None

        lookback = (
            start_dt - timedelta(minutes=context_minutes) if start_dt else None
        )
        rows = self.dao.fetch_evidence(student_id, lookback, end_dt)
        rows = [row for row in rows if not end_dt or parse_dt(row["window_end"]) <= end_dt]
        candidates = [row for row in rows if not start_dt or parse_dt(row["window_start"]) >= start_dt]
        if not candidates:
            return ToolResult(tool="get_visual_evidence", ok=False, error="指定时间段没有完整视觉证据")
        target = candidates[-1]
        context_rows = [row for row in rows if row.get("id") != target.get("id")]
        recent = [
            self.dao.evidence_to_domain(row).prompt_payload()
            for row in context_rows[-max_windows:]
        ]
        latest = self.dao.evidence_to_domain(target).prompt_payload()
        data: dict[str, Any] = {
            **latest,
            "window_count": len(rows),
            "recent_windows": recent,
        }

        return ToolResult(
            tool="get_visual_evidence",
            data=data,
            refs=flatten_refs(data, "visual"),
        )
