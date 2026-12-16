"""Graph assembly and the high-level ``LearningAgent`` façade."""

from __future__ import annotations

from typing import Any
import time

from ..config import AppConfig, load_config
from ..logging import configure_logging, get_logger
from ..memory.dao import LearningDAO
from ..schemas import LearningState
from ..tools.registry import build_registry
from .nodes import AgentDeps, AgentNodes
from .routes import (
    route_after_collect,
    route_after_prepare,
    route_after_report_validate,
    route_after_validate,
    route_entry,
)
from .state import AgentState

log = get_logger("graph.build")


def _report_empty(state: AgentState) -> dict[str, Any]:
    return {
        "final_answer": "当天没有可用的学习数据，无法生成日报。",
        "report_md": "",
    }


def build_graph(deps: AgentDeps):
    from langgraph.graph import END, START, StateGraph

    nodes = AgentNodes(deps)
    graph = StateGraph(AgentState)

    graph.add_node("prepare", nodes.prepare)
    graph.add_node("fetch_visual", nodes.fetch_visual)
    graph.add_node("compute_statistics", nodes.compute_statistics)
    graph.add_node("fetch_history", nodes.fetch_history)
    graph.add_node("analyze", nodes.analyze)
    graph.add_node("validate", nodes.validate)
    graph.add_node("retry_analysis", nodes.retry_analysis)
    graph.add_node("fallback", nodes.fallback)
    graph.add_node("persist", nodes.persist)

    graph.add_node("plan_tools", nodes.plan_tools)
    graph.add_node("execute_tools", nodes.execute_tools)
    graph.add_node("answer", nodes.answer)

    graph.add_node("report_collect", nodes.report_collect)
    graph.add_node("report_generate", nodes.report_generate)
    graph.add_node("report_validate", nodes.report_validate)
    graph.add_node("report_fallback", nodes.report_fallback)
    graph.add_node("report_persist", nodes.report_persist)
    graph.add_node("report_empty", _report_empty)

    graph.add_conditional_edges(
        START,
        route_entry,
        {
            "state_analysis": "prepare",
            "open_question": "plan_tools",
            "daily_report": "report_collect",
        },
    )

    # --- analysis path -----------------------------------------------------
    graph.add_conditional_edges(
        "prepare",
        route_after_prepare,
        {"skip": "persist", "tools": "fetch_visual", "empty": END},
    )
    graph.add_edge("fetch_visual", "compute_statistics")
    graph.add_edge("compute_statistics", "fetch_history")
    graph.add_edge("fetch_history", "analyze")
    graph.add_edge("analyze", "validate")
    graph.add_conditional_edges(
        "validate",
        route_after_validate,
        {"retry": "retry_analysis", "fallback": "fallback", "persist": "persist"},
    )
    graph.add_edge("retry_analysis", "analyze")
    graph.add_edge("fallback", "persist")
    graph.add_edge("persist", END)

    # --- open question path ------------------------------------------------
    graph.add_edge("plan_tools", "execute_tools")
    graph.add_edge("execute_tools", "answer")
    graph.add_edge("answer", END)

    # --- report path -------------------------------------------------------
    graph.add_conditional_edges(
        "report_collect",
        route_after_collect,
        {"error": "report_empty", "generate": "report_generate"},
    )
    graph.add_edge("report_generate", "report_validate")
    graph.add_conditional_edges(
        "report_validate",
        route_after_report_validate,
        {"retry": "report_generate", "fallback": "report_fallback", "persist": "report_persist"},
    )
    graph.add_edge("report_fallback", "report_persist")
    graph.add_edge("report_persist", END)
    graph.add_edge("report_empty", END)

    return graph.compile()


class LearningAgent:
    """User-facing entry point for analysis / Q&A / daily reports."""

    def __init__(
        self,
        config: AppConfig | None = None,
        llm: Any = None,
        dao: LearningDAO | None = None,
        semantic=None,
        student_id: str | None = None,
        enable_semantic: bool = True,
    ):
        self.config = config or load_config()
        configure_logging(self.config.app.log_level)
        self.student_id = student_id or self.config.app.student_id
        self.dao = dao or LearningDAO(self.config.resolve_path(self.config.memory.sqlite_path))

        if llm is None:
            from ..llm.local_qwen import LocalQwenChatModel

            llm = LocalQwenChatModel(
                model_path=str(self.config.resolve_path(self.config.llm.model_path)),
                device=self.config.llm.device,
                dtype=self.config.llm.dtype,
                temperature=self.config.llm.temperature,
                top_p=self.config.llm.top_p,
                max_new_tokens=self.config.llm.max_new_tokens,
                context_length=self.config.llm.context_length,
                enable_thinking=self.config.llm.enable_thinking,
            )
        self.llm = llm

        if semantic is None and enable_semantic:
            try:
                from ..memory.vector_store import build_semantic_memory

                semantic = build_semantic_memory(self.config)
            except Exception as exc:  # pragma: no cover - optional dependency
                log.warning("semantic memory disabled: %s", exc)
                semantic = None
        self.semantic = semantic

        self.registry = build_registry(self.dao, self.semantic, self.config)
        self._graph = build_graph(
            AgentDeps(
                config=self.config,
                dao=self.dao,
                registry=self.registry,
                semantic=self.semantic,
                llm=self.llm,
                model_name=self.config.llm.model_path.split("/")[-1],
            )
        )

    # ------------------------------------------------------------------ api
    def analyze(
        self,
        window_start: str | None = None,
        window_end: str | None = None,
        trigger_type: str = "periodic",
        student_id: str | None = None,
        *, persist: bool = True,
    ) -> dict[str, Any]:
        state: AgentState = {
            "started_at": time.monotonic(),
            "task_type": "state_analysis",
            "persist_result": persist,
            "trigger_type": trigger_type,
            "student_id": student_id or self.student_id,
            "window_start": window_start,
            "window_end": window_end,
        }
        return self._graph.invoke(state)

    def ask(self, question: str, student_id: str | None = None) -> str:
        state: AgentState = {
            "started_at": time.monotonic(),
            "task_type": "open_question",
            "trigger_type": "manual",
            "student_id": student_id or self.student_id,
            "user_message": question,
        }
        result = self._graph.invoke(state)
        return result.get("final_answer", "")

    def report(self, date: str | None = None, student_id: str | None = None) -> str:
        state: AgentState = {
            "started_at": time.monotonic(),
            "task_type": "daily_report",
            "trigger_type": "manual",
            "student_id": student_id or self.student_id,
            "report_date": date,
        }
        result = self._graph.invoke(state)
        return result.get("report_md") or result.get("final_answer", "")

    def status(self) -> dict[str, Any]:
        latest = self.dao.latest_student_state(self.student_id)
        if not latest:
            return {"student_id": self.student_id, "state": None}
        return {
            "student_id": self.student_id,
            "state": latest["learning_state"],
            "confidence": latest["confidence"],
            "timestamp": latest["timestamp"],
            "suggestion": latest["suggestion"],
            "is_uncertain": latest["learning_state"] == LearningState.UNCERTAIN.value,
        }
