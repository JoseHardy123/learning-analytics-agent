"""Memory tool: structured history (SQLite) + semantic recall (ChromaDB)."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from ..config import AppConfig
from ..logging import get_logger
from ..memory.dao import LearningDAO
from ..memory.vector_store import SemanticMemory
from ..schemas import ToolResult
from ..utils import parse_dt
from ..validation.evidence_checker import flatten_refs

log = get_logger("tools.memory")

QUERY_TYPES = ("structured_state", "history_window", "similar_event", "event_detail")


class MemoryTool:
    def __init__(
        self,
        dao: LearningDAO,
        semantic: SemanticMemory | None,
        config: AppConfig,
    ):
        self.dao = dao
        self.semantic = semantic
        self.cfg = config

    # ------------------------------------------------------------------ api
    def run(
        self,
        student_id: str,
        query_type: str,
        start: str | datetime | None = None,
        end: str | datetime | None = None,
        event_id: str | None = None,
        query_text: str | None = None,
        top_k: int | None = None,
    ) -> ToolResult:
        if query_type not in QUERY_TYPES:
            return ToolResult(
                tool="memory_query",
                ok=False,
                error=f"query_type 必须是 {QUERY_TYPES} 之一，收到 {query_type!r}",
            )
        try:
            if query_type == "structured_state":
                data = self._structured_state(student_id, start, end)
            elif query_type == "history_window":
                data = self._history_window(student_id, start, end)
            elif query_type == "similar_event":
                data = self._similar_event(student_id, query_text, top_k, start)
            else:
                data = self._event_detail(student_id, event_id)
        except Exception as exc:  # pragma: no cover - defensive
            log.warning("memory query failed: %s", exc)
            return ToolResult(tool="memory_query", ok=False, error=str(exc))

        if data is None:
            return ToolResult(
                tool="memory_query",
                ok=False,
                error="没有检索到符合条件的历史记录",
            )
        return ToolResult(
            tool="memory_query",
            data=data,
            refs=flatten_refs(data, "memory"),
        )

    # ------------------------------------------------------------- handlers
    def _structured_state(
        self, student_id: str, start: Any, end: Any
    ) -> dict[str, Any] | None:
        rows = self.dao.fetch_student_states(student_id, parse_dt(start), parse_dt(end))
        if not rows:
            return None
        records = []
        for row in rows[-30:]:
            records.append(
                {
                    "timestamp": row["timestamp"],
                    "learning_state": row["learning_state"],
                    "confidence": round(float(row["confidence"]), 3),
                    "expression_state": row["expression_state"],
                    "suggestion": row["suggestion"],
                    "evidence": row["evidence"][:3],
                }
            )
        return {"query_type": "structured_state", "count": len(rows), "records": records}

    def _history_window(
        self, student_id: str, start: Any, end: Any
    ) -> dict[str, Any] | None:
        rows = self.dao.fetch_evidence(student_id, parse_dt(start), parse_dt(end))
        if not rows:
            return None
        windows = []
        for row in rows:
            windows.append(
                {
                    "window_start": row["window_start"],
                    "window_end": row["window_end"],
                    "presence_ratio": round(row["presence_ratio"], 3),
                    "eye_closed_ratio": round(row["eye_closed_ratio"], 3),
                    "head_down_ratio": round(row["head_down_ratio"], 3),
                    "avg_head_pitch": round(row["avg_head_pitch"], 1),
                    "top1_expression": row["top1_expression"],
                    "continuous_study_minutes": round(
                        row["continuous_study_minutes"], 1
                    ),
                }
            )
        return {
            "query_type": "history_window",
            "count": len(rows),
            "windows": windows[-12:],
        }

    def _similar_event(
        self,
        student_id: str,
        query_text: str | None,
        top_k: int | None,
        start: Any,
    ) -> dict[str, Any] | None:
        if self.semantic is None:
            return {"query_type": "similar_event", "count": 0, "events": [],
                    "note": "语义记忆未启用"}
        text = query_text or self._default_query(student_id, start)
        hits = self.semantic.query(
            text=text,
            student_id=student_id,
            top_k=top_k or self.cfg.memory.top_k,
            threshold=self.cfg.memory.similarity_threshold,
            before=(parse_dt(start) or datetime.now()).timestamp(),
        )
        verified = []
        for hit in hits:
            row = self._event_detail(student_id, hit["id"])
            if row and row["summary"] == hit["document"] and parse_dt(row["end_time"]) <= (parse_dt(start) or datetime.now()):
                verified.append(hit)
        hits = verified
        if not hits:
            return {
                "query_type": "similar_event",
                "count": 0,
                "events": [],
                "note": "没有足够相似的历史事件",
                "query_text": text,
            }
        return {
            "query_type": "similar_event",
            "count": len(hits),
            "query_text": text,
            "events": hits,
        }

    def _event_detail(self, student_id: str, event_id: str | None) -> dict[str, Any] | None:
        if not event_id:
            return None
        row = self.dao.get_event(event_id)
        return row if row and row["student_id"] == student_id else None

    # -------------------------------------------------------------- helpers
    def _default_query(self, student_id: str, start: Any) -> str:
        when = parse_dt(start)
        latest = self.dao.get_evidence_at(student_id, when) if when else self.dao.latest_evidence(student_id)
        if not latest:
            return "当前学习状态"
        distribution = latest.get("expression_distribution") or {}
        negative = sum(distribution.get(k, 0.0) for k in ("sadness", "fear", "anger", "disgust"))
        return (
            f"连续学习约 {latest['continuous_study_minutes']:.0f} 分钟，"
            f"闭眼比例 {latest['eye_closed_ratio']:.0%}，"
            f"低头比例 {latest['head_down_ratio']:.0%}，"
            f"负面表情占比约 {negative:.0%}"
        )
