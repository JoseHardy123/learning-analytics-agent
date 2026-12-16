"""Event-driven triggering: call the LLM on change, not on every frame."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np

from ..config import AppConfig
from ..logging import get_logger
from ..memory.dao import LearningDAO
from ..schemas import VisualEvidence

log = get_logger("trigger")


@dataclass
class TriggerDecision:
    should: bool
    reason: str = "none"
    detail: str = ""


class TriggerManager:
    def __init__(self, config: AppConfig, dao: LearningDAO, student_id: str):
        self.cfg = config
        self.dao = dao
        self.student_id = student_id
        self.last_trigger_ts: datetime | None = None
        self.last_analysis_ts: datetime | None = None
        self._absent = False
        self._prev_present: bool | None = None
        self._baseline_cache: tuple[datetime, dict[str, float]] | None = None

    # ------------------------------------------------------------- baseline
    def _baseline(self, ref: datetime) -> dict[str, float]:
        if self._baseline_cache and (ref - self._baseline_cache[0]) < timedelta(minutes=30):
            return self._baseline_cache[1]
        start = ref - timedelta(days=self.cfg.trigger.baseline_days + 1)
        rows = self.dao.fetch_evidence(self.student_id, start, ref - timedelta(days=1))
        stats: dict[str, float] = {}
        if rows:
            hours = np.array([datetime.fromisoformat(r["window_start"]).hour for r in rows])
            mask = np.abs(hours - ref.hour) <= 2
            selected = [r for r, keep in zip(rows, mask) if keep]
            if len(selected) < 5:
                selected = rows[-200:]
            for metric in ("eye_closed_ratio", "head_down_ratio", "head_away_ratio"):
                values = np.array([float(r[metric]) for r in selected])
                stats[metric] = float(values.mean())
                stats[f"{metric}_std"] = float(values.std(ddof=0))
        self._baseline_cache = (ref, stats)
        return stats

    # ------------------------------------------------------------- evaluate
    def evaluate(self, evidence: VisualEvidence, now: datetime | None = None) -> TriggerDecision:
        now = now or evidence.window_end

        absent = (evidence.continuous_absence_minutes >= self.cfg.trigger.absence_minutes_for_absent
                  and evidence.presence_ratio < self.cfg.perception.presence_threshold * 0.6)
        if absent != self._absent:
            self._absent = absent
            self._prev_present = evidence.presence_ratio >= self.cfg.perception.presence_threshold
            self._mark(now)
            return TriggerDecision(True, "absence_threshold" if absent else "presence_change")

        if absent:
            return TriggerDecision(True, "absence_rule")
        if self.last_trigger_ts and now - self.last_trigger_ts < timedelta(
            minutes=self.cfg.trigger.cooldown_minutes
        ):
            return TriggerDecision(False, "cooldown")

        present = evidence.presence_ratio >= self.cfg.perception.presence_threshold
        if self._prev_present is not None and present != self._prev_present:
            self._prev_present = present
            self._mark(now)
            return TriggerDecision(
                True,
                "presence_change",
                f"在岗状态变为 {'在岗' if present else '离岗'}",
            )
        self._prev_present = present

        baseline = self._baseline(now)
        if baseline:
            mean = baseline.get("eye_closed_ratio", 0.0)
            std = baseline.get("eye_closed_ratio_std", 0.0)
            if std > 1e-3:
                z = (evidence.eye_closed_ratio - mean) / std
                if z >= self.cfg.trigger.eye_closed_zscore:
                    self._mark(now)
                    return TriggerDecision(
                        True,
                        "eye_closure_spike",
                        f"闭眼比例 {evidence.eye_closed_ratio:.0%}，z={z:.1f}",
                    )
            down_mean = baseline.get("head_down_ratio", 0.0)
            if (
                evidence.head_down_ratio
                >= down_mean + self.cfg.trigger.head_down_ratio_delta
            ):
                self._mark(now)
                return TriggerDecision(
                    True,
                    "head_down_increase",
                    f"低头比例 {evidence.head_down_ratio:.0%}，基线 {down_mean:.0%}",
                )

        if evidence.continuous_study_minutes >= self.cfg.trigger.continuous_study_minutes:
            if not self.last_trigger_ts or now - self.last_trigger_ts > timedelta(
                minutes=self.cfg.trigger.cooldown_minutes
            ):
                self._mark(now)
                return TriggerDecision(
                    True,
                    "long_study",
                    f"连续学习 {evidence.continuous_study_minutes:.0f} 分钟",
                )

        if (
            self.last_analysis_ts is None
            or now - self.last_analysis_ts
            >= timedelta(minutes=self.cfg.trigger.periodic_minutes)
        ):
            self._mark(now)
            return TriggerDecision(True, "periodic", "周期兜底分析")

        return TriggerDecision(False, "no_change")

    def _mark(self, now: datetime) -> None:
        self.last_trigger_ts = now
        self.last_analysis_ts = now
