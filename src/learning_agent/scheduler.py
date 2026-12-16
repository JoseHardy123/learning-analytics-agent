"""Scheduled jobs: daily report generation + periodic vector reindex."""

from __future__ import annotations

from datetime import date
from typing import Any

from .config import AppConfig
from .logging import get_logger
from .memory.dao import LearningDAO

log = get_logger("scheduler")


class DailyReportScheduler:
    """Wraps APScheduler so the CLI and API share one job definition."""

    def __init__(self, config: AppConfig, agent: Any | None = None, *, agent_factory=None):
        self.config = config
        self._agent = agent
        self._factory = agent_factory
        self._scheduler: Any = None

    @property
    def agent(self):
        if self._agent is None:
            from .graph.build import LearningAgent

            self._agent = self._factory() if self._factory else LearningAgent(self.config)
        return self._agent

    def run_once(self, report_date: str | None = None) -> str:
        day = report_date or date.today().isoformat()
        log.info("generating scheduled daily report for %s", day)
        markdown = self.agent.report(day)
        log.info("daily report generated (%d chars)", len(markdown))
        return markdown

    def start(self, blocking: bool = False) -> Any:
        from apscheduler.schedulers.background import BackgroundScheduler
        from apscheduler.schedulers.blocking import BlockingScheduler

        hour, minute = (int(part) for part in self.config.report.daily_time.split(":"))
        scheduler_cls = BlockingScheduler if blocking else BackgroundScheduler
        scheduler = scheduler_cls(timezone=self.config.app.timezone)
        scheduler.add_job(
            self.run_once,
            trigger="cron",
            hour=hour,
            minute=minute,
            id="daily_report",
            replace_existing=True,
            misfire_grace_time=3600,
        )
        scheduler.start()
        self._scheduler = scheduler
        log.info("scheduler started: daily report at %02d:%02d", hour, minute)
        return scheduler

    def stop(self) -> None:
        if self._scheduler is not None:
            self._scheduler.shutdown(wait=False)
            self._scheduler = None


def reindex_events(config: AppConfig, student_id: str, days: int = 30) -> int:
    """Rebuild the semantic index from SQLite state events."""
    from datetime import datetime, timedelta

    from .memory.vector_store import build_semantic_memory

    dao = LearningDAO(config.resolve_path(config.memory.sqlite_path))
    semantic = build_semantic_memory(config)
    start = datetime.now() - timedelta(days=days)
    events = dao.list_events(student_id, start=start)
    for event in events:
        from .schemas import EventType, StateEvent

        semantic.add_event(
            StateEvent(
                event_id=event["event_id"],
                student_id=event["student_id"],
                event_type=EventType(event["event_type"]),
                start_time=datetime.fromisoformat(event["start_time"]),
                end_time=datetime.fromisoformat(event["end_time"]),
                duration_minutes=event["duration_minutes"],
                summary=event["summary"],
                evidence_snapshot=event["evidence_snapshot"],
                window_ids=event["window_ids"],
            )
        )
    return len(events)
