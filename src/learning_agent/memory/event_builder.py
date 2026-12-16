"""Turn window-level state records into representative ``state_event`` rows.

Only meaningful runs are promoted (>= ``min_duration_minutes``); the summary is
template-generated so writing memory never costs an extra LLM call.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Iterable

import numpy as np

from ..schemas import EventType, StateEvent

STATE_TO_EVENT: dict[str, EventType] = {
    "fatigued": EventType.FATIGUE,
    "distracted": EventType.DISTRACTION,
    "absent": EventType.ABSENCE,
    "focused": EventType.FOCUS,
}


def _parse(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value
    if not value:
        return None
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(str(value), fmt)
        except ValueError:
            continue
    try:
        return datetime.fromisoformat(str(value))
    except ValueError:
        return None


def _overlap(windows: list[dict], start: datetime, end: datetime) -> list[dict]:
    picked = []
    for w in windows:
        ws = _parse(w.get("window_start"))
        we = _parse(w.get("window_end"))
        if ws is None or we is None:
            continue
        if we > start and ws < end:
            picked.append(w)
    return picked


def _mean(windows: list[dict], key: str) -> float:
    values = [float(w.get(key) or 0.0) for w in windows]
    return float(np.mean(values)) if values else 0.0


def _max(windows: list[dict], key: str) -> float:
    values = [float(w.get(key) or 0.0) for w in windows]
    return float(np.max(values)) if values else 0.0


SUMMARY_TEMPLATES = {
    EventType.FATIGUE: (
        "在 {start}-{end} 期间持续疲劳约 {duration:.0f} 分钟："
        "闭眼比例平均 {eye:.0%}，低头比例 {down:.0%}，连续学习约 {study:.0f} 分钟。"
    ),
    EventType.DISTRACTION: (
        "在 {start}-{end} 期间持续分心约 {duration:.0f} 分钟："
        "偏头比例 {away:.0%}，平均偏转 {yaw:.0f}°，在岗比例 {presence:.0%}。"
    ),
    EventType.ABSENCE: (
        "在 {start}-{end} 期间离开工位约 {duration:.0f} 分钟。"
    ),
    EventType.FOCUS: (
        "在 {start}-{end} 期间保持专注约 {duration:.0f} 分钟，在岗比例 {presence:.0%}。"
    ),
}


class EventBuilder:
    def __init__(
        self,
        min_duration_minutes: float = 3.0,
        event_types: Iterable[EventType] = (
            EventType.FATIGUE,
            EventType.DISTRACTION,
            EventType.ABSENCE,
        ),
    ):
        self.min_duration_minutes = min_duration_minutes
        self.event_types = set(event_types)

    def build(
        self,
        student_id: str,
        states: list[dict[str, Any]],
        windows: list[dict[str, Any]] | None = None,
    ) -> list[StateEvent]:
        if not states:
            return []
        windows = windows or []
        ordered = sorted(states, key=lambda s: str(s.get("timestamp")))
        events: list[StateEvent] = []

        run: list[dict[str, Any]] = []

        def flush() -> None:
            if not run:
                return
            event = self._make_event(student_id, run, windows)
            if event is not None:
                events.append(event)
            run.clear()

        for record in ordered:
            previous = _parse(run[-1].get("window_end")) if run else None
            current = _parse(record.get("window_start"))
            if run and (record.get("learning_state") != run[-1].get("learning_state")
                        or not previous or previous != current):
                flush()
            run.append(record)
        flush()

        events.sort(key=lambda e: e.start_time)
        return events

    # --------------------------------------------------------------- helpers
    def _make_event(
        self, student_id: str, run: list[dict[str, Any]], windows: list[dict[str, Any]]
    ) -> StateEvent | None:
        state = run[0].get("learning_state")
        event_type = STATE_TO_EVENT.get(str(state))
        if event_type is None or event_type not in self.event_types:
            return None

        start = _parse(run[0].get("window_start")) or _parse(run[0].get("timestamp"))
        end = _parse(run[-1].get("window_end")) or _parse(run[-1].get("timestamp"))
        if start is None or end is None:
            return None

        window_seconds = 60.0
        if run[0].get("window_end") and run[0].get("window_start"):
            ws, we = _parse(run[0]["window_start"]), _parse(run[0]["window_end"])
            if ws and we:
                window_seconds = (we - ws).total_seconds()
        duration = max(0.0, (end - start).total_seconds() / 60.0)
        if duration <= 0:
            duration = window_seconds / 60.0
        if duration < self.min_duration_minutes:
            return None

        used_windows = _overlap(windows, start, end)
        snapshot = {
            "window_count": len(used_windows),
            "duration_minutes": round(duration, 1),
            "avg_eye_closed_ratio": round(_mean(used_windows, "eye_closed_ratio"), 4),
            "max_eye_closed_ratio": round(_max(used_windows, "eye_closed_ratio"), 4),
            "avg_head_down_ratio": round(_mean(used_windows, "head_down_ratio"), 4),
            "avg_head_away_ratio": round(_mean(used_windows, "head_away_ratio"), 4),
            "avg_head_pitch": round(_mean(used_windows, "avg_head_pitch"), 2),
            "avg_head_yaw": round(_mean(used_windows, "avg_head_yaw"), 2),
            "avg_presence_ratio": round(_mean(used_windows, "presence_ratio"), 4),
            "max_continuous_study_minutes": round(
                _max(used_windows, "continuous_study_minutes"), 1
            ),
            "top1_expression": used_windows[-1].get("top1_expression", "neutral")
            if used_windows
            else "neutral",
        }

        summary = SUMMARY_TEMPLATES[event_type].format(
            start=start.strftime("%H:%M"),
            end=end.strftime("%H:%M"),
            duration=snapshot["duration_minutes"],
            eye=snapshot["avg_eye_closed_ratio"],
            down=snapshot["avg_head_down_ratio"],
            away=snapshot["avg_head_away_ratio"],
            study=snapshot["max_continuous_study_minutes"],
            presence=snapshot["avg_presence_ratio"],
            yaw=abs(snapshot["avg_head_yaw"]),
        )
        event_id = f"EVT_{student_id}_{start:%Y%m%d_%H%M%S_%f}_{event_type.value}"
        return StateEvent(
            event_id=event_id,
            student_id=student_id,
            event_type=event_type,
            start_time=start,
            end_time=end,
            duration_minutes=round(duration, 1),
            summary=summary,
            evidence_snapshot=snapshot,
            window_ids=[int(w["id"]) for w in used_windows if w.get("id") is not None],
        )
