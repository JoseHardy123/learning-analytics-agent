#!/usr/bin/env python
"""Export the live prompt templates to docs/PROMPTS.md.

The doc is generated from the code, so it can never drift from what the model
actually receives.

    python scripts/dump_prompts.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from learning_agent.llm.prompts import (  # noqa: E402
    ANALYSIS_SYSTEM_PROMPT,
    QA_SYSTEM_PROMPT,
    REPORT_SYSTEM_PROMPT,
    ROUTER_SYSTEM_PROMPT,
    TOOL_SYSTEM_PROMPT,
    analysis_user_prompt,
    report_user_prompt,
)
from learning_agent.schemas import AnalysisResult, DailyReportPayload  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT_ROOT / "docs" / "PROMPTS.md"

SAMPLE_VISUAL = {
    "student_id": "student_001",
    "window": {"start": "15:20:00", "end": "15:21:00", "seconds": 60.0},
    "presence_ratio": 0.96,
    "face_valid_ratio": 0.91,
    "avg_face_confidence": 0.95,
    "expression_distribution": {
        "anger": 0.073, "contempt": 0.133, "disgust": 0.033, "fear": 0.028,
        "happiness": 0.167, "neutral": 0.371, "sadness": 0.101, "surprise": 0.095,
    },
    "expression_frames": 118,
    "top1_expression": "neutral",
    "top1_expression_confidence": 0.371,
    "avg_head_pitch": 18.2,
    "avg_head_yaw": 6.4,
    "avg_head_roll": 2.1,
    "head_down_ratio": 0.58,
    "head_away_ratio": 0.13,
    "eye_closed_ratio": 0.31,
    "long_eye_closure_count": 3,
    "avg_eye_closure_duration": 0.72,
    "continuous_study_minutes": 95.0,
    "continuous_absence_minutes": 0.0,
    "evidence_quality": "high",
}

SAMPLE_STATISTICS = {
    "recent_hour_aggregate": {
        "window_count": 60,
        "effective_study_minutes": 58.0,
        "metrics": {"eye_closed_ratio": 0.31, "head_down_ratio": 0.55},
    },
    "baseline_comparison": {
        "metric_comparison": {
            "eye_closed_ratio": {
                "label": "平均闭眼比例", "current": 0.31,
                "baseline_mean": 0.09, "delta": 0.22, "zscore": 2.4, "pct_change": 244.4,
            },
            "head_down_ratio": {
                "label": "低头时间占比", "current": 0.55,
                "baseline_mean": 0.18, "delta": 0.37, "zscore": 2.1, "pct_change": 205.6,
            },
        }
    },
}

SAMPLE_SIGNALS = {
    "eye_closed_high": True,
    "head_down_high": True,
    "head_away_high": False,
    "long_session": True,
    "presence_low": False,
    "absence_over_5min": False,
    "focused_pattern": False,
    "evidence_quality": "high",
    "z_scores": {"eye_closed_ratio": 2.4, "head_down_ratio": 2.1},
    "thresholds": {
        "eye_closed_high": 0.30, "head_down_high": 0.50,
        "head_away_high": 0.32, "long_session_minutes": 90.0,
    },
}

SAMPLE_REPORT_STATS = {
    "effective_study_minutes": 314.0,
    "presence_minutes": 382.0,
    "absence_minutes": 68.0,
    "max_continuous_study_minutes": 96.0,
    "window_count": 12,
    "state_minutes": {"focused": 180.0, "fatigued": 45.0, "absent": 68.0},
    "low_focus_periods": [{"start": "14:20", "end": "14:48", "windows": 2}],
}


def _fence(text: str, lang: str = "text") -> str:
    return f"```{lang}\n{text.strip()}\n```"


def main() -> int:
    analysis_user = analysis_user_prompt(
        visual=SAMPLE_VISUAL,
        statistics=SAMPLE_STATISTICS,
        history={"query_type": "history_window", "count": 8, "windows": []},
        similar_events=[],
        allowed_refs=[
            "visual.eye_closed_ratio", "visual.head_down_ratio",
            "statistics.baseline_comparison.metric_comparison.eye_closed_ratio.delta",
        ],
        signals=SAMPLE_SIGNALS,
    )
    report_user = report_user_prompt(
        date_str="2026-12-15", stats=SAMPLE_REPORT_STATS, baseline=None, similar_events=[]
    )

    doc = f"""# 提示词（由 `scripts/dump_prompts.py` 生成，勿手改）

所有提示词都定义在 `src/learning_agent/llm/prompts.py`，修改后重新运行脚本更新本文档。

## 生成参数

| 参数 | 值 | 位置 |
|---|---|---|
| temperature | 0.2 | `configs/default.yaml: llm.temperature` |
| top_p | 0.8 | `llm.top_p` |
| max_new_tokens | 1024（状态分析实际 512） | `llm.max_new_tokens` / `graph/nodes.py` |
| context_length | 16384 | `llm.context_length` |
| enable_thinking | false | `llm.enable_thinking` |

## 1. 状态分析 System Prompt

{_fence(ANALYSIS_SYSTEM_PROMPT)}

## 2. 状态分析 User Prompt（结构化输入）

由 `analysis_user_prompt()` 生成，字段固定为：

| 字段 | 内容 |
|---|---|
| `task` | `analyze_current_state` |
| `deterministic_signals` | 程序按阈值 + 个人基线算出的布尔信号（主要判据） |
| `visual_evidence` | 当前窗口的视觉证据（见下例） |
| `personal_baseline_and_comparison` | 最近一小时聚合 + 与个人基线的差值/z-score |
| `history_context` | 当天历史窗口（最多 4 条） |
| `similar_history_events` | ChromaDB 检索到的相似历史事件（top 3） |
| `allowed_evidence_refs` | 允许引用的字段白名单 |
| `output_schema` | `AnalysisResult` 的 JSON Schema |

实际样例：

{_fence(analysis_user, "json")}

## 3. 日报 System Prompt

{_fence(REPORT_SYSTEM_PROMPT)}

日报 User Prompt 样例：

{_fence(report_user, "json")}

## 4. 开放式问答（路由 + 回答）

路由 System Prompt（输出 `ToolPlan` JSON）：

{_fence(ROUTER_SYSTEM_PROMPT)}

回答 System Prompt：

{_fence(QA_SYSTEM_PROMPT)}

## 5. 工具调用说明（扩展接口，主流程由程序调度）

{_fence(TOOL_SYSTEM_PROMPT)}

## 附：输出结构

`AnalysisResult`：

{_fence(json.dumps(AnalysisResult.model_json_schema(), ensure_ascii=False, indent=2), "json")}

`DailyReportPayload`：

{_fence(json.dumps(DailyReportPayload.model_json_schema(), ensure_ascii=False, indent=2), "json")}
"""
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(doc, encoding="utf-8")
    print(f"wrote {OUTPUT} ({len(doc)} chars)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
