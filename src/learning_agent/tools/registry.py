"""LangChain tool wrappers over the three deterministic tools."""

from __future__ import annotations

import json
from typing import Any, Callable

from pydantic import BaseModel, Field

from ..config import AppConfig
from ..schemas import ToolResult
from .memory import MemoryTool
from .statistics import METRICS, OPS, StatisticsTool
from .visual import VisualTool


class VisualArgs(BaseModel):
    start: str | None = Field(None, description="起始时间，ISO 格式，如 2026-12-15T14:00:00")
    end: str | None = Field(None, description="结束时间，ISO 格式")


class MemoryArgs(BaseModel):
    query_type: str = Field(
        ...,
        description="structured_state（具体历史状态）| history_window（时间范围窗口数据）"
        "| similar_event（语义相似历史事件）| event_detail（按事件ID回查）",
    )
    start: str | None = Field(None, description="起始时间，ISO 格式")
    end: str | None = Field(None, description="结束时间，ISO 格式")
    event_id: str | None = Field(None, description="事件 ID，如 EVT_20261215_1520_fatigue")
    query_text: str | None = Field(None, description="语义检索用的自然语言描述")
    top_k: int | None = Field(None, description="返回条数，默认 3")


class StatisticsArgs(BaseModel):
    op: str = Field(..., description=f"操作类型：{'|'.join(OPS)}")
    start: str | None = Field(None, description="起始时间，ISO 格式")
    end: str | None = Field(None, description="结束时间，ISO 格式")
    metric: str | None = Field(None, description=f"指标名：{'|'.join(METRICS)}")
    baseline_days: int | None = Field(None, description="基线天数，默认 7")


class ToolRegistry:
    """Owns the three tools and exposes both LLM specs and execution."""

    def __init__(
        self,
        visual: VisualTool,
        memory: MemoryTool,
        statistics: StatisticsTool,
        config: AppConfig,
    ):
        self.visual = visual
        self.memory = memory
        self.statistics = statistics
        self.cfg = config
        self._executors: dict[str, Callable[..., ToolResult]] = {
            "get_visual_evidence": lambda student_id, **kw: self.visual.run(
                student_id=student_id, **kw
            ),
            "memory_query": lambda student_id, **kw: self.memory.run(
                student_id=student_id, **kw
            ),
            "statistics_query": lambda student_id, **kw: self.statistics.run(
                student_id=student_id, **kw
            ),
        }

    # ----------------------------------------------------------------- specs
    def specs(self) -> list[Any]:
        from langchain_core.tools import StructuredTool

        def _visual(start: str | None = None, end: str | None = None) -> str:
            return self._json(self.visual.run(self.cfg.app.student_id, start=start, end=end))

        def _memory(
            query_type: str,
            start: str | None = None,
            end: str | None = None,
            event_id: str | None = None,
            query_text: str | None = None,
            top_k: int | None = None,
        ) -> str:
            return self._json(
                self.memory.run(
                    self.cfg.app.student_id,
                    query_type=query_type,
                    start=start,
                    end=end,
                    event_id=event_id,
                    query_text=query_text,
                    top_k=top_k,
                )
            )

        def _statistics(
            op: str,
            start: str | None = None,
            end: str | None = None,
            metric: str | None = None,
            baseline_days: int | None = None,
        ) -> str:
            return self._json(
                self.statistics.run(
                    self.cfg.app.student_id,
                    op=op,
                    start=start,
                    end=end,
                    metric=metric,
                    baseline_days=baseline_days,
                )
            )

        return [
            StructuredTool.from_function(
                func=_visual,
                name="get_visual_evidence",
                description=(
                    "获取当前或指定时间段的视觉证据：在岗比例、人脸证据有效率、表情概率分布、"
                    "头部姿态、闭眼比例、连续学习时长。只返回观察量，不下结论。"
                ),
                args_schema=VisualArgs,
            ),
            StructuredTool.from_function(
                func=_memory,
                name="memory_query",
                description=(
                    "查询历史状态与相似历史事件。query_type=structured_state 查某个时间点的"
                    "学习状态；history_window 查时间范围内的窗口数据；similar_event 用语义检索"
                    "找历史上相似的状态事件；event_detail 按 event_id 回查完整事件。"
                ),
                args_schema=MemoryArgs,
            ),
            StructuredTool.from_function(
                func=_statistics,
                name="statistics_query",
                description=(
                    "对数据做确定性统计，LLM 不要自己算数。op=aggregate 汇总时长/比例；"
                    "distribution 状态与表情占比；duration 各状态时长；trend 按天趋势；"
                    "baseline 个人历史基线；compare 当前与基线对比（含差值和 z-score）。"
                ),
                args_schema=StatisticsArgs,
            ),
        ]

    # -------------------------------------------------------------- execution
    def execute(self, name: str, args: dict[str, Any], student_id: str) -> ToolResult:
        executor = self._executors.get(name)
        if executor is None:
            return ToolResult(tool=name, ok=False, error=f"未知工具: {name}")
        try:
            return executor(student_id=student_id, **args)
        except TypeError as exc:
            return ToolResult(tool=name, ok=False, error=f"参数错误: {exc}")
        except Exception as exc:  # pragma: no cover - defensive
            return ToolResult(tool=name, ok=False, error=str(exc))

    @staticmethod
    def _json(result: ToolResult) -> str:
        return json.dumps(result.model_dump(), ensure_ascii=False, default=str)


def build_registry(dao, semantic, config: AppConfig) -> ToolRegistry:
    return ToolRegistry(
        visual=VisualTool(dao, config),
        memory=MemoryTool(dao, semantic, config),
        statistics=StatisticsTool(dao, config),
        config=config,
    )