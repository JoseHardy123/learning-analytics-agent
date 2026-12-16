"""Command line interface."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime

from .config import load_config
from .logging import configure_logging, get_logger
from .utils import parse_day, day_bounds

log = get_logger("cli")


def _cmd_analyze(args: argparse.Namespace) -> int:
    from .runner import SessionRunner

    config = load_config(args.config)
    configure_logging(config.app.log_level)
    start_wall = datetime.fromisoformat(args.start_time) if args.start_time else None

    if args.no_llm:
        from .memory.dao import LearningDAO
        from .perception.pipeline import PerceptionPipeline

        dao = LearningDAO(config.resolve_path(config.memory.sqlite_path))
        pipeline = PerceptionPipeline(config)
        try:
            windows = pipeline.run(
                args.source,
                student_id=args.student,
                start_wall_time=start_wall,
                on_window=dao.insert_evidence,
                max_seconds=args.max_seconds,
            )
        finally:
            pipeline.close()
    else:
        runner = SessionRunner(config)
        windows = runner.run(
            args.source,
            student_id=args.student,
            start_wall_time=start_wall,
            max_seconds=args.max_seconds,
            analyze=not args.no_analyze,
        )

    print(f"windows={len(windows)}")
    for window in windows:
        print(
            json.dumps(
                {
                    "window": f"{window.window_start:%H:%M}-{window.window_end:%H:%M}",
                    "presence": round(window.presence_ratio, 3),
                    "eye_closed": round(window.eye_closed_ratio, 3),
                    "head_down": round(window.head_down_ratio, 3),
                    "top1": window.top1_expression,
                    "quality": window.quality.value,
                    "study_minutes": round(window.continuous_study_minutes, 1),
                },
                ensure_ascii=False,
            )
        )
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    from .graph.build import LearningAgent

    config = load_config(args.config)
    configure_logging(config.app.log_level)
    agent = LearningAgent(config)
    markdown = agent.report(args.date, student_id=args.student)
    print(markdown)
    return 0


def _cmd_chat(args: argparse.Namespace) -> int:
    from .graph.build import LearningAgent

    config = load_config(args.config)
    configure_logging(config.app.log_level)
    agent = LearningAgent(config)
    print(agent.ask(" ".join(args.question), student_id=args.student))
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    from .memory.dao import LearningDAO

    config = load_config(args.config)
    configure_logging(config.app.log_level)
    dao = LearningDAO(config.resolve_path(config.memory.sqlite_path))
    latest = dao.latest_student_state(args.student or config.app.student_id)
    if not latest:
        print("还没有状态记录，先运行 `learning-agent analyze --source <video>`")
        return 1
    print(json.dumps(latest, ensure_ascii=False, indent=2, default=str))
    return 0


def _cmd_events(args: argparse.Namespace) -> int:
    from .memory.dao import LearningDAO

    config = load_config(args.config)
    configure_logging(config.app.log_level)
    dao = LearningDAO(config.resolve_path(config.memory.sqlite_path))
    day = parse_day(args.date)
    start, end = day_bounds(day)
    events = dao.list_events(args.student or config.app.student_id, start, end)
    if not events:
        print("没有状态事件")
        return 0
    for event in events:
        print(
            f"{event['start_time']} ~ {event['end_time']}  "
            f"[{event['event_type']}]  {event['summary']}"
        )
    return 0


def _cmd_rebuild(args: argparse.Namespace) -> int:
    """Rebuild state events + vector index from what is already in SQLite."""
    from .memory.dao import LearningDAO
    from .memory.event_builder import EventBuilder
    from .memory.vector_store import build_semantic_memory

    config = load_config(args.config)
    configure_logging(config.app.log_level)
    dao = LearningDAO(config.resolve_path(config.memory.sqlite_path))
    day = parse_day(args.date)
    start, end = day_bounds(day)
    states = dao.fetch_student_states(args.student or config.app.student_id, start, end)
    windows = dao.fetch_evidence(args.student or config.app.student_id, start, end)
    events = EventBuilder(config.memory.event_min_duration_minutes).build(
        args.student or config.app.student_id, states, windows
    )
    semantic = build_semantic_memory(config) if not args.no_index else None
    for event in events:
        dao.insert_event(event)
        if semantic is not None:
            semantic.add_event(event)
    print(f"rebuilt {len(events)} events")
    return 0


def _cmd_schedule(args: argparse.Namespace) -> int:
    """Run the daily-report scheduler (blocking by default)."""
    from .memory.dao import LearningDAO
    from .scheduler import DailyReportScheduler

    config = load_config(args.config)
    configure_logging(config.app.log_level)
    dao = LearningDAO(config.resolve_path(config.memory.sqlite_path))

    if args.once:
        from .graph.build import LearningAgent

        agent = LearningAgent(config, dao=dao)
        print(agent.report(args.date))
        return 0

    scheduler = DailyReportScheduler(config)
    try:
        scheduler.start(blocking=True)
    except KeyboardInterrupt:
        scheduler.stop()
    return 0


def _cmd_reindex(args: argparse.Namespace) -> int:
    from .scheduler import reindex_events

    config = load_config(args.config)
    configure_logging(config.app.log_level)
    count = reindex_events(config, args.student or config.app.student_id, args.days)
    print(f"reindexed {count} events")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    config = load_config(args.config)
    configure_logging(config.app.log_level)
    import os
    from .api.server import create_app
    host = args.host or config.server.host
    if host not in ("127.0.0.1", "localhost", "::1") and not os.getenv("LEARNING_AGENT_PASSWORD"):
        raise SystemExit("非本机监听需要设置 LEARNING_AGENT_PASSWORD 并使用 HTTPS")
    uvicorn.run(
        create_app(config, schedule=not args.no_schedule),
        host=host,
        limit_concurrency=16,
        ws_max_size=4 * 1024 * 1024,
        port=args.port or config.server.port,
        reload=False,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="learning-agent", description=__doc__)
    parser.add_argument("--config", default=None, help="YAML 配置文件路径")
    sub = parser.add_subparsers(dest="command", required=True)

    analyze = sub.add_parser("analyze", help="运行感知管线（可选 LLM 分析）")
    analyze.add_argument("--source", required=True, help="视频文件路径 / 0（摄像头）/ RTSP 地址")
    analyze.add_argument("--student", default=None)
    analyze.add_argument("--start-time", default=None, help="把视频第 0 秒映射到该墙钟时间")
    analyze.add_argument("--max-seconds", type=float, default=None)
    analyze.add_argument("--no-llm", action="store_true", help="只做视觉感知并入库")
    analyze.add_argument("--no-analyze", action="store_true", help="不触发 LLM 分析")
    analyze.set_defaults(func=_cmd_analyze)

    report = sub.add_parser("report", help="生成学习日报")
    report.add_argument("--date", default="today")
    report.add_argument("--student", default=None, help="学习者 ID（默认取配置）")
    report.set_defaults(func=_cmd_report)

    chat = sub.add_parser("chat", help="向 Agent 提问")
    chat.add_argument("question", nargs="+")
    chat.add_argument("--student", default=None, help="学习者 ID（默认取配置）")
    chat.set_defaults(func=_cmd_chat)

    status = sub.add_parser("status", help="查看最近一次状态")
    status.add_argument("--student", default=None)
    status.set_defaults(func=_cmd_status)

    events = sub.add_parser("events", help="列出当天状态事件")
    events.add_argument("--date", default="today")
    events.add_argument("--student", default=None)
    events.set_defaults(func=_cmd_events)

    rebuild = sub.add_parser("rebuild", help="从 SQLite 重建事件与向量索引")
    rebuild.add_argument("--date", default="today")
    rebuild.add_argument("--student", default=None)
    rebuild.add_argument("--no-index", action="store_true")
    rebuild.set_defaults(func=_cmd_rebuild)

    schedule = sub.add_parser("schedule", help="每日 21:00 自动生成日报")
    schedule.add_argument("--once", action="store_true", help="立即生成一次后退出")
    schedule.add_argument("--date", default="today")
    schedule.set_defaults(func=_cmd_schedule)

    reindex = sub.add_parser("reindex", help="从 SQLite 重建向量记忆索引")
    reindex.add_argument("--days", type=int, default=30)
    reindex.add_argument("--student", default=None)
    reindex.set_defaults(func=_cmd_reindex)

    serve = sub.add_parser("serve", help="启动 Web 看板")
    serve.add_argument("--host", default=None)
    serve.add_argument("--port", type=int, default=None)
    serve.add_argument("--no-schedule", action="store_true", help="不启动定时日报")
    serve.set_defaults(func=_cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
