"""FastAPI service: dashboard, uploads, live camera stream."""

from __future__ import annotations

import asyncio
import json
import threading
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .access import Access, MAX_UPLOAD_BYTES
from ..trigger.trigger_manager import TriggerManager
from ..schemas import VisualEvidence
from ..config import PROJECT_ROOT, AppConfig, load_config
from ..logging import get_logger
from ..memory.dao import LearningDAO
from ..utils import day_bounds, parse_day

WEB_DIR = PROJECT_ROOT / "web"

log = get_logger("api.server")


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


def create_app(config: AppConfig | None = None, *, schedule=False) -> FastAPI:
    config = config or load_config()
    dao = LearningDAO(config.resolve_path(config.memory.sqlite_path))
    analyze_lock = threading.Lock()
    pending = threading.BoundedSemaphore(3)

    def get_agent():
        return jobs.get_agent()

    from .jobs import JobManager
    from .live import LiveAnalysisStore

    jobs = JobManager(config, dao)
    analysis_store = LiveAnalysisStore()

    @asynccontextmanager
    async def lifespan(app):
        from ..scheduler import DailyReportScheduler
        timer = DailyReportScheduler(config, agent_factory=get_agent)
        if schedule:
            timer.start()
        try:
            yield
        finally:
            if schedule:
                timer.stop()

    app = FastAPI(title="学习状态分析 Agent", version="0.2.0", lifespan=lifespan)
    app.add_middleware(Access, student=config.app.student_id)
    if WEB_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    def _page(name: str) -> FileResponse:
        target = WEB_DIR / name
        if not target.exists():
            raise HTTPException(404, f"web/{name} not found")
        return FileResponse(target)

    @app.get("/")
    def index():
        return _page("index.html")

    @app.get("/live")
    def live_page():
        return _page("live.html")

    # ------------------------------------------------------------------ data
    @app.get("/api/status")
    def status(student: str = Query(default=config.app.student_id)):
        latest_state = dao.latest_student_state(student)
        latest_evidence = dao.latest_evidence(student)
        return {
            "student_id": student,
            "state": latest_state,
            "evidence": latest_evidence,
            "server_time": datetime.now().isoformat(timespec="seconds"),
        }

    @app.get("/api/timeline")
    def timeline(
        date_str: str = Query(default="today", alias="date"),
        student: str = Query(default=config.app.student_id),
    ):
        try:
            day = parse_day(date_str)
        except ValueError as exc:
            raise HTTPException(422, "日期应为 YYYY-MM-DD、today 或 yesterday") from exc
        start, end = day_bounds(day)
        windows = dao.fetch_evidence(student, start, end)
        states = dao.fetch_student_states(student, start, end)
        return {
            "date": day.isoformat(),
            "windows": windows[-600:],
            "states": states[-600:],
        }

    @app.get("/api/summary")
    def summary(
        date_str: str = Query(default="today", alias="date"),
        student: str = Query(default=config.app.student_id),
    ):
        from ..tools.statistics import StatisticsTool

        try:
            day = parse_day(date_str)
        except ValueError as exc:
            raise HTTPException(422, "日期应为 YYYY-MM-DD、today 或 yesterday") from exc
        start, end = day_bounds(day)
        result = StatisticsTool(dao, config).run(
            "aggregate", student, start=start, end=end
        )
        return {
            "date": day.isoformat(),
            "ok": result.ok,
            "data": result.data,
            "error": result.error,
        }

    @app.get("/api/events")
    def events(
        date_str: str = Query(default="today", alias="date"),
        student: str = Query(default=config.app.student_id),
    ):
        try:
            day = parse_day(date_str)
        except ValueError as exc:
            raise HTTPException(422, "日期应为 YYYY-MM-DD、today 或 yesterday") from exc
        start, end = day_bounds(day)
        return {"events": dao.list_events(student, start, end)}

    @app.get("/api/report")
    def report(
        date_str: str = Query(default="today", alias="date"),
        student: str = Query(default=config.app.student_id),
        generate: bool = Query(default=False),
    ):
        try:
            day = parse_day(date_str)
        except ValueError as exc:
            raise HTTPException(422, "日期应为 YYYY-MM-DD、today 或 yesterday") from exc
        if generate:
            raise HTTPException(405, "请用 POST 生成日报")
        existing = dao.get_daily_summary(student, day)
        return {"exists": True, **existing} if existing else {"exists": False, "date": day.isoformat()}

    @app.post("/api/report")
    def generate_report(
        date_str: str = Query(default="today", alias="date"),
        student: str = Query(default=config.app.student_id),
    ):
        try:
            day = parse_day(date_str)
        except ValueError as exc:
            raise HTTPException(422, "无效日期") from exc
        if not dao.fetch_evidence(student, *day_bounds(day), limit=1):
            return {"exists": False, "generated": False, "report_md": "当天没有可用记录。"}
        if not pending.acquire(blocking=False):
            raise HTTPException(429, "分析队列已满")
        try:
            markdown = get_agent().report(day.isoformat(), student_id=student)
        finally:
            pending.release()
        record = dao.get_daily_summary(student, day) or {}
        return {"exists": bool(record), "generated": bool(record), "report_md": markdown, **record}

    @app.post("/api/ask")
    def ask(request: AskRequest, student: str = Query(default=config.app.student_id)):
        if not request.question.strip():
            raise HTTPException(400, "question is empty")
        if not pending.acquire(blocking=False):
            raise HTTPException(429, "分析队列已满")
        try:
            answer = get_agent().ask(request.question, student_id=student)
        except Exception as exc:  # pragma: no cover - model/runtime error
            log.exception("ask failed")
            raise HTTPException(500, "问答失败，请查看服务日志") from exc
        finally:
            pending.release()
        return {"question": request.question, "answer": answer}

    @app.get("/api/live/recent")
    def live_recent(
        limit: int = Query(default=10, ge=1, le=50),
        student: str | None = Query(default=None),
    ):
        """Recent live analyses — lets the page recover results the WS missed."""
        return {"analyses": analysis_store.recent(limit, student_id=student or config.app.student_id)}

    @app.get("/api/health")
    def health():
        return {"ok": True, "windows": dao.count_evidence(config.app.student_id)}

    # --------------------------------------------------------------- uploads
    @app.post("/api/jobs")
    async def create_job(
        file: UploadFile = File(...),
        student: str | None = Form(default=None),
        analyze: bool = Form(default=True),
    ):
        content_type = (file.content_type or "").lower()
        if content_type and not content_type.startswith("video/"):
            raise HTTPException(415, f"只支持视频文件，收到 {content_type}")

        if student and student != config.app.student_id:
            raise HTTPException(403, "学生与实例不匹配")
        uploads = dao.db_path.parent / "uploads"
        uploads.mkdir(parents=True, exist_ok=True)
        suffix = Path(file.filename or "upload.mp4").suffix or ".mp4"
        if suffix.lower() not in {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}:
            raise HTTPException(415, "不支持的视频后缀")
        destination = uploads / f"{uuid.uuid4().hex}{suffix}"

        submitted = False
        try:
            size = 0
            with open(destination, "xb") as handle:
                while chunk := await file.read(1024 * 1024):
                    size += len(chunk)
                    if size > MAX_UPLOAD_BYTES:
                        raise HTTPException(413, "视频超过 500 MiB")
                    await asyncio.to_thread(handle.write, chunk)
            if not size:
                raise HTTPException(400, "空文件")
            job = await asyncio.to_thread(jobs.submit, destination, student, analyze, temporary=True)
            submitted = True
            return job.to_dict()
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(429, str(exc)) from exc
        finally:
            if not submitted:
                destination.unlink(missing_ok=True)

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str):
        job = jobs.get(job_id)
        if job is None or job.student_id != config.app.student_id:
            raise HTTPException(404, "job not found")
        return job.to_dict()

    # ------------------------------------------------------------- live feed
    @app.websocket("/ws/live")
    async def live_stream(websocket: WebSocket):
        from .live import LiveSession

        await websocket.accept()
        send_lock = asyncio.Lock()
        session: LiveSession | None = None
        loop = asyncio.get_running_loop()

        async def push(payload: dict[str, Any]) -> None:
            async with send_lock:
                await websocket.send_json(payload)

        trigger = TriggerManager(config, dao, config.app.student_id)

        def _persist_window(payload):
            evidence = VisualEvidence.model_validate(payload["evidence"])
            dao.insert_evidence(evidence)
            return trigger.evaluate(evidence)

        async def dispatch(sid, payload):
            try:
                await asyncio.to_thread(analyze_window, sid, payload)
            finally:
                pending.release()

        def analyze_window(student_id: str, payload: dict[str, Any]) -> None:
            """Run the LLM on a completed live window without blocking frames."""
            window = payload.get("window") or {}
            start_clock = window.get("start", "")
            evidence = payload["evidence"]
            started = time.perf_counter()

            def record(entry: dict[str, Any]) -> None:
                entry.setdefault("window", start_clock)
                entry["finished_at"] = datetime.now().isoformat(timespec="seconds")
                entry["duration_seconds"] = round(time.perf_counter() - started, 1)
                analysis_store.add(entry)
                try:
                    asyncio.run_coroutine_threadsafe(
                        push({"type": "analysis", **entry}), loop
                    )
                except Exception:  # socket already closed — store still has it
                    pass

            try:
                with analyze_lock:
                    result = get_agent().analyze(
                        student_id=student_id,
                        window_start=evidence["window_start"],
                        window_end=evidence["window_end"],
                        trigger_type=payload["reason"],
                    )
                status = result.get("validation_status")
                record(
                    {
                        "student_id": student_id,
                        "window": start_clock,
                        "status": status,
                        "analysis": result.get("analysis"),
                        "errors": result.get("validation_errors") or [],
                        "raw_output": (result.get("raw_output") or "")[:800]
                        if status != "passed"
                        else "",
                    }
                )
            except Exception as exc:  # pragma: no cover - model errors
                log.warning("live analysis failed: %s", exc)
                record(
                    {
                        "student_id": student_id,
                        "window": start_clock,
                        "status": "error",
                        "error": str(exc),
                    }
                )

        try:
            while True:
                message = await websocket.receive()
                if message["type"] == "websocket.disconnect":
                    break

                text = message.get("text")
                if text:
                    control = json.loads(text)
                    kind = control.get("type")
                    if kind == "start":
                        student_id = control.get("student") or config.app.student_id
                        seconds = float(control.get("window_seconds") or config.perception.window_seconds)
                        if student_id != config.app.student_id or not 5 <= seconds <= 3600:
                            await websocket.close(code=1008)
                            return
                        trigger = TriggerManager(config, dao, student_id)
                        session = await asyncio.to_thread(LiveSession, config,
                            student_id=student_id,
                            window_seconds=seconds,
                        )
                        await push(
                            {
                                "type": "ready",
                                "student_id": student_id,
                                "window_seconds": session.window_seconds,
                            }
                        )
                    elif kind == "reset" and session is not None:
                        session.reset()
                        trigger = TriggerManager(config, dao, session.student_id)
                        await push({"type": "reset"})
                    elif kind == "ping":
                        await push({"type": "pong"})
                    continue

                data = message.get("bytes")
                if not data or session is None:
                    continue
                if len(data) > 4 * 1024 * 1024:
                    await websocket.close(code=1009)
                    return
                frame = await asyncio.to_thread(cv2.imdecode, np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if frame is None:
                    continue
                if frame.shape[0] * frame.shape[1] > 3840 * 2160:
                    await websocket.close(code=1009)
                    return
                result = await asyncio.to_thread(session.process, frame)
                await push(result)

                completed = result.get("completed")
                if completed:
                    decision = await asyncio.to_thread(_persist_window, completed)
                    if not decision.should:
                        continue
                    if not pending.acquire(blocking=False):
                        await push({"type": "analysis", "status": "error",
                                    "window": completed["window"]["start"], "error": "分析队列已满"})
                        continue
                    completed["reason"] = decision.reason
                    asyncio.create_task(dispatch(session.student_id, completed))
                    await push({"type": "analysis_pending", "window": completed["window"]["start"]})
        except WebSocketDisconnect:
            log.info("live client disconnected")
        except Exception as exc:  # pragma: no cover - transport errors
            log.warning("live stream error: %s", exc)
            try:
                await push({"type": "error", "message": str(exc)})
            except RuntimeError:
                pass
        finally:
            try:
                await websocket.close()
            except Exception:
                pass

    return app
