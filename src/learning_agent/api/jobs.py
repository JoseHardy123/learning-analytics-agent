"""In-process background jobs for uploaded videos.

Uploads are long-running (decode + detect + LLM), so the HTTP request only
enqueues a job; the UI polls ``GET /api/jobs/{id}`` for progress and results.
"""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import AppConfig
from ..logging import get_logger
from ..memory.dao import LearningDAO
from ..perception.pipeline import PerceptionPipeline
from ..perception.video_source import probe
from ..schemas import VisualEvidence
from ..trigger.trigger_manager import TriggerManager

log = get_logger("api.jobs")

MAX_JOBS = 32


@dataclass
class Job:
    id: str
    student_id: str
    source_path: str
    analyze: bool
    status: str = "queued"  # queued | running | done | error
    progress: float = 0.0
    message: str = "排队中"
    duration_seconds: float | None = None
    windows: list[dict[str, Any]] = field(default_factory=list)
    analyses: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    processed_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "student_id": self.student_id,
            "status": self.status,
            "progress": round(self.progress, 3),
            "message": self.message,
            "duration_seconds": self.duration_seconds,
            "processed_seconds": self.processed_seconds,
            "windows": list(self.windows),
            "analyses": list(self.analyses),
            "error": self.error,
            "elapsed_seconds": round(
                (self.finished_at or time.time()) - self.created_at, 1
            ),
        }


class JobManager:
    def __init__(self, config: AppConfig, dao: LearningDAO):
        self.config = config
        self.dao = dao
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._agent: Any = None
        self._agent_lock = threading.Lock()
        self._slots = threading.BoundedSemaphore(2)

    # ------------------------------------------------------------------ api
    def submit(
        self, source_path: str | Path, student_id: str | None = None, analyze: bool = True, *, temporary=False
    ) -> Job:
        job = Job(
            id=uuid.uuid4().hex[:12],
            student_id=student_id or self.config.app.student_id,
            source_path=str(source_path),
            analyze=analyze,
        )
        try:
            meta = probe(str(source_path))
        except Exception as exc:
            raise ValueError("无法读取视频元数据") from exc
        if (not meta["opened"] or not 0 < meta["fps"] <= 240
                or meta["frames"] <= 0 or min(meta["width"], meta["height"]) <= 0
                or meta["width"] * meta["height"] > 3840 * 2160):
            raise ValueError("视频无法解码或参数不支持")
        job.duration_seconds = meta["frames"] / meta["fps"]
        if job.duration_seconds > 4 * 3600:
            raise ValueError("视频不可超过 4 小时")
        if not self._slots.acquire(blocking=False):
            raise RuntimeError("已有两个视频任务，请稍后再试")
        with self._lock:
            self._jobs[job.id] = job
            self._prune()
        threading.Thread(target=self._worker, args=(job, temporary), daemon=True).start()
        log.info("job %s queued: %s (analyze=%s)", job.id, source_path, analyze)
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    # ---------------------------------------------------------------- worker
    def _worker(self, job, temporary):
        try:
            self._run(job)
        except Exception as exc:
            log.exception("upload job failed")
            job.status = "error"
            job.error = str(exc)
        finally:
            job.finished_at = time.time()
            self._slots.release()
            if temporary:
                Path(job.source_path).unlink(missing_ok=True)

    def _run(self, job: Job) -> None:
        job.status = "running"
        job.message = "加载视觉模型…"
        pipeline = PerceptionPipeline(self.config)
        trigger = TriggerManager(self.config, self.dao, job.student_id)
        target = []

        def on_window(evidence: VisualEvidence) -> None:
            payload = evidence.prompt_payload()
            payload["quality"] = evidence.quality.value
            payload["window_index"] = len(job.windows)
            job.windows.append(payload)
            job.processed_seconds += evidence.window_seconds
            if job.duration_seconds:
                job.progress = min(
                    0.85, 0.85 * job.processed_seconds / max(1.0, job.duration_seconds)
                )
            job.message = f"已处理 {len(job.windows)} 个窗口"

        try:
            evidences = pipeline.run(
                job.source_path, student_id=job.student_id, on_window=on_window
            )
        except Exception as exc:  # pragma: no cover - decode/model errors
            log.exception("job %s failed", job.id)
            job.status = "error"
            job.error = f"{type(exc).__name__}: {exc}"
            job.message = "处理失败"
            job.finished_at = time.time()
            return
        finally:
            pipeline.close()

        job.progress = 0.85
        if not evidences:
            raise ValueError("没有有效视频窗口")
        # Do not leave half of a broken upload in the student's timeline.
        with self.dao.atomic():
            for evidence in evidences:
                self.dao.insert_evidence(evidence)
                if job.analyze:
                    decision = trigger.evaluate(evidence)
                    if decision.should:
                        target.append((evidence, decision.reason))
        if target:
            agent = self.get_agent()
            for index, (evidence, reason) in enumerate(target):
                job.message = f"LLM 分析 {index + 1}/{len(target)}"
                try:
                    result = agent.analyze(
                        student_id=job.student_id,
                        window_start=evidence.window_start.isoformat(),
                        window_end=evidence.window_end.isoformat(),
                        trigger_type=reason,
                    )
                    job.analyses.append(
                        {
                            "window": evidence.window_start.strftime("%H:%M"),
                            "window_end": evidence.window_end.strftime("%H:%M"),
                            "status": result.get("validation_status"),
                            "analysis": result.get("analysis"),
                            "retry_count": result.get("retry_count", 0),
                            "errors": result.get("validation_errors") or [],
                            "raw_output": (result.get("raw_output") or "")[:800]
                            if result.get("validation_status") != "passed"
                            else "",
                        }
                    )
                except Exception as exc:  # pragma: no cover
                    job.analyses.append(
                        {
                            "window": evidence.window_start.strftime("%H:%M"),
                            "status": "error",
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
                job.progress = 0.85 + 0.15 * (index + 1) / len(target)

        if any(item.get("status") in ("error", "no_data") for item in job.analyses):
            raise RuntimeError("部分窗口分析失败，已保留成功结果")
        job.status = "done"
        job.progress = 1.0
        job.message = f"完成：{len(job.windows)} 个窗口"
        job.finished_at = time.time()
        log.info("job %s done (%d windows)", job.id, len(job.windows))

    def get_agent(self):
        with self._agent_lock:
            if self._agent is None:
                from ..graph.build import LearningAgent

                self._agent = LearningAgent(self.config, dao=self.dao)
            return self._agent

    def _prune(self) -> None:
        if len(self._jobs) <= MAX_JOBS:
            return
        finished = sorted(
            (job for job in self._jobs.values() if job.status in ("done", "error")),
            key=lambda job: job.created_at,
        )
        for job in finished[: len(self._jobs) - MAX_JOBS]:
            self._jobs.pop(job.id, None)
