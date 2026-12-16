"""Glue: perception windows -> SQLite -> trigger -> LangGraph analysis."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Callable

from .config import AppConfig, load_config
from .graph.build import LearningAgent
from .logging import get_logger
from .memory.dao import LearningDAO
from .perception.pipeline import PerceptionPipeline
from .schemas import VisualEvidence
from .trigger.trigger_manager import TriggerManager

log = get_logger("runner")


class SessionRunner:
    def __init__(
        self,
        config: AppConfig | None = None,
        agent: LearningAgent | None = None,
        pipeline: PerceptionPipeline | None = None,
    ):
        self.config = config or load_config()
        self.dao = LearningDAO(self.config.resolve_path(self.config.memory.sqlite_path))
        self.agent = agent or LearningAgent(self.config, dao=self.dao)
        self.pipeline = pipeline or PerceptionPipeline(self.config)
        self.trigger = TriggerManager(self.config, self.dao, self.config.app.student_id)

    def run(
        self,
        source: str | int,
        student_id: str | None = None,
        start_wall_time: datetime | None = None,
        max_seconds: float | None = None,
        analyze: bool = True,
        on_window: Callable[[VisualEvidence, Any], None] | None = None,
    ) -> list[VisualEvidence]:
        student_id = student_id or self.config.app.student_id
        self.trigger = TriggerManager(self.config, self.dao, student_id)
        analyses: list[dict[str, Any]] = []

        def handle(evidence: VisualEvidence) -> None:
            self.dao.insert_evidence(evidence)
            decision = self.trigger.evaluate(evidence)
            result = None
            if analyze and decision.should:
                log.info("trigger=%s (%s)", decision.reason, decision.detail)
                result = self.agent.analyze(
                    student_id=evidence.student_id,
                    window_start=evidence.window_start.isoformat(),
                    window_end=evidence.window_end.isoformat(),
                    trigger_type=decision.reason,
                )
                analyses.append(result)
            if on_window is not None:
                on_window(evidence, result)

        try:
            windows = self.pipeline.run(
                source,
                student_id=student_id,
                start_wall_time=start_wall_time,
                on_window=handle,
                max_seconds=max_seconds,
            )
        finally:
            self.pipeline.close()
        log.info("session done: %d windows, %d analyses", len(windows), len(analyses))
        return windows
