#!/usr/bin/env python
"""Seed realistic multi-day study data (no camera needed).

Produces 60s visual-evidence windows, matching student_state records, state
events and vector-memory entries, so the dashboard / reports / RAG can be
demonstrated offline.

Usage:
    python scripts/seed_demo.py --days 4 --reset
"""

from __future__ import annotations

import argparse
import os
import random
import sys
from datetime import date, datetime, time, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from learning_agent.config import load_config  # noqa: E402
from learning_agent.memory.dao import LearningDAO  # noqa: E402
from learning_agent.memory.event_builder import EventBuilder  # noqa: E402
from learning_agent.schemas import (  # noqa: E402
    ExpressionDistribution,
    ExpressionState,
    LearningState,
    StudentStateRecord,
    VisualEvidence,
)

PROFILES = {
    "focused": dict(
        presence=0.97, eye_closed=0.04, head_down=0.08, pitch=8.0, yaw=4.0,
        head_away=0.03, expression={"neutral": 0.6, "happiness": 0.2, "sadness": 0.1},
    ),
    "normal": dict(
        presence=0.95, eye_closed=0.08, head_down=0.18, pitch=12.0, yaw=8.0,
        head_away=0.08, expression={"neutral": 0.55, "happiness": 0.15, "sadness": 0.15},
    ),
    "fatigued": dict(
        presence=0.92, eye_closed=0.34, head_down=0.58, pitch=24.0, yaw=6.0,
        head_away=0.12, expression={"neutral": 0.45, "sadness": 0.28, "fear": 0.06},
    ),
    "distracted": dict(
        presence=0.88, eye_closed=0.09, head_down=0.22, pitch=10.0, yaw=34.0,
        head_away=0.42, expression={"neutral": 0.5, "happiness": 0.12, "surprise": 0.08},
    ),
    "absent": dict(
        presence=0.05, eye_closed=0.0, head_down=0.0, pitch=0.0, yaw=0.0,
        head_away=0.0, expression={"neutral": 1.0},
    ),
}


def build_day_schedule(day: date, rng: random.Random) -> list[tuple[datetime, int, str]]:
    """Return (start, minutes, profile) blocks for one day."""
    blocks: list[tuple[datetime, int, str]] = []

    def at(hour: int, minute: int = 0) -> datetime:
        return datetime.combine(day, time(hour, minute))

    blocks += [(at(8, 40), 80, "focused"), (at(10, 0), 20, "normal")]
    blocks += [(at(10, 20), 60, "focused"), (at(11, 20), 30, "fatigued")]
    blocks += [(at(12, 0), 90, "absent")]  # lunch
    blocks += [(at(13, 40), 70, "focused"), (at(14, 50), 30, "normal")]

    fatigue_start = at(15, 20 + rng.randint(0, 10))
    blocks += [(fatigue_start, 28 + rng.randint(0, 8), "fatigued")]
    resume = fatigue_start + timedelta(minutes=40)
    blocks += [(resume, int((at(16, 55)-resume).total_seconds() // 60), "focused")]
    blocks += [(at(16, 55), 25, "distracted")]
    blocks += [(at(17, 30), 15, "normal")]
    return sorted(blocks)


def seed(
    days: int = 4,
    student: str | None = None,
    reset: bool = False,
    index: bool = True,
) -> None:
    if days < 1:
        raise ValueError("days must be positive")
    os.environ["LEARNING_AGENT_DEMO"] = "1"
    config = load_config()
    student = student or config.app.student_id
    db_path = config.resolve_path(config.memory.sqlite_path)
    chroma_path = config.resolve_path(config.memory.chroma_path)

    if reset:
        import shutil
        shutil.rmtree(chroma_path, ignore_errors=True)
        for suffix in ("", "-wal", "-shm"):
            Path(str(db_path) + suffix).unlink(missing_ok=True)
    dao = LearningDAO(db_path)

    semantic = None
    if index:
        try:
            from learning_agent.memory.vector_store import build_semantic_memory

            semantic = build_semantic_memory(config)
        except Exception as exc:  # pragma: no cover
            print(f"[warn] semantic memory unavailable: {exc}")

    rng = random.Random(20261215)
    today = date.today()
    total_windows = 0
    total_events = 0

    for offset in range(days - 1, -1, -1):
        day = today - timedelta(days=offset)
        states: list[dict] = []
        windows: list[dict] = []
        study_minutes = 0.0
        absence_minutes = 0.0
        previous_profile = ""
        previous_end = None

        for start, minutes, profile in build_day_schedule(day, rng):
            params = PROFILES[profile]
            if previous_end and start - previous_end > timedelta(minutes=config.perception.study_gap_minutes):
                study_minutes = 0
            previous_end = start + timedelta(minutes=minutes)
            window_count = minutes
            for i in range(window_count):
                window_start = start + timedelta(minutes=i)
                window_end = window_start + timedelta(minutes=1)
                jitter = lambda value, amp: max(0.0, min(1.0, value + rng.uniform(-amp, amp)))  # noqa: E731

                if profile == "absent":
                    absence_minutes += 1
                else:
                    if previous_profile == "absent":
                        study_minutes = 0.0
                    study_minutes += 1
                    absence_minutes = 0.0
                previous_profile = profile

                distribution = ExpressionDistribution(
                    **{k: max(0.0, v + rng.uniform(-0.03, 0.03)) for k, v in params["expression"].items()}
                )
                top1, top1_conf = distribution.top1()
                evidence = VisualEvidence(
                    student_id=student,
                    window_start=window_start,
                    window_end=window_end,
                    window_seconds=60.0,
                    frames_total=300,
                    frames_with_face=int(300 * params["presence"]),
                    expression_frames=int(120 * params["presence"]),
                    presence_ratio=jitter(params["presence"], 0.02),
                    face_valid_ratio=jitter(params["presence"] * 0.97, 0.02),
                    avg_face_confidence=0.93 if params["presence"] > 0.5 else 0.2,
                    expression_distribution=distribution,
                    top1_expression=top1,
                    top1_expression_confidence=top1_conf,
                    avg_head_pitch=params["pitch"] + rng.uniform(-1.5, 1.5),
                    avg_head_yaw=params["yaw"] + rng.uniform(-2, 2),
                    avg_head_roll=2.0 + rng.uniform(-1, 1),
                    head_down_ratio=jitter(params["head_down"], 0.04),
                    head_away_ratio=jitter(params["head_away"], 0.03),
                    eye_closed_ratio=jitter(params["eye_closed"], 0.03),
                    long_eye_closure_count=3 if profile == "fatigued" else 0,
                    avg_eye_closure_duration=1.9 if profile == "fatigued" else 0.0,
                    continuous_study_minutes=study_minutes,
                    continuous_absence_minutes=absence_minutes,
                )
                evidence_id = dao.insert_evidence(evidence)
                total_windows += 1
                windows.append(
                    {
                        "id": evidence_id,
                        "window_start": window_start.strftime("%Y-%m-%dT%H:%M:%S"),
                        "window_end": window_end.strftime("%Y-%m-%dT%H:%M:%S"),
                        "eye_closed_ratio": evidence.eye_closed_ratio,
                        "head_down_ratio": evidence.head_down_ratio,
                        "head_away_ratio": evidence.head_away_ratio,
                        "avg_head_pitch": evidence.avg_head_pitch,
                        "avg_head_yaw": evidence.avg_head_yaw,
                        "presence_ratio": evidence.presence_ratio,
                        "continuous_study_minutes": evidence.continuous_study_minutes,
                        "top1_expression": evidence.top1_expression,
                    }
                )

                confidence = {
                    "focused": 0.86, "normal": 0.7, "fatigued": 0.82,
                    "distracted": 0.74, "absent": 0.92,
                }[profile]
                dao.insert_student_state(
                    StudentStateRecord(
                        student_id=student,
                        timestamp=window_end,
                        learning_state=LearningState(profile),
                        confidence=confidence,
                        expression_state=ExpressionState.NEUTRAL
                        if profile == "normal"
                        else ExpressionState.POSITIVE
                        if profile == "focused"
                        else ExpressionState.NEUTRAL_NEGATIVE,
                        expression_confidence=0.6,
                        evidence=[
                            f"闭眼比例 {evidence.eye_closed_ratio:.0%}",
                            f"低头比例 {evidence.head_down_ratio:.0%}",
                            f"连续学习 {evidence.continuous_study_minutes:.0f} 分钟",
                        ],
                        evidence_refs=["visual.eye_closed_ratio", "visual.head_down_ratio"],
                        suggestion={
                            "focused": "保持当前节奏",
                            "normal": "注意短暂放松",
                            "fatigued": "建议休息 10 分钟",
                            "distracted": "回到当前任务",
                            "absent": "回到工位后先回顾上次进度",
                        }[profile],
                        trigger_type="seed",
                        model_name="seed",
                        window_start=window_start,
                        window_end=window_end,
                    )
                )
                states.append(
                    {
                        "timestamp": window_end.strftime("%Y-%m-%dT%H:%M:%S"),
                        "learning_state": profile,
                        "confidence": confidence,
                        "window_start": window_start.strftime("%Y-%m-%dT%H:%M:%S"),
                        "window_end": window_end.strftime("%Y-%m-%dT%H:%M:%S"),
                    }
                )

        events = EventBuilder(config.memory.event_min_duration_minutes).build(
            student, states, windows
        )
        unique = {event.event_id: event for event in events}
        for event in unique.values():
            dao.insert_event(event)
            if semantic is not None:
                semantic.add_event(event)
        total_events += len(unique)

    print(f"seeded {total_windows} windows and {total_events} events for {student}")
    if semantic is not None:
        print(f"vector memory entries: {semantic.count()}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=4, help="历史天数（含今天）")
    parser.add_argument("--student", default=None)
    parser.add_argument("--reset", action="store_true", help="只重置 data/demo 的演示数据库和索引")
    parser.add_argument("--no-index", action="store_true")
    args = parser.parse_args()
    seed(days=args.days, student=args.student, reset=args.reset, index=not args.no_index)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
